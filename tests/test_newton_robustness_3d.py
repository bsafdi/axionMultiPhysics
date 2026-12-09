"""Robustness and reporting of the static Newton solve of the 3D engine (docs/design_format.md, "Static nonlinear
solves"): the reduced 3D subset of the strategy matrix, the reasons, continuation that scales the bodies' offsets with
the background, the Armijo search for every iron design, the proximal gauge refresh, saturation statistics, refusals
at parse time, and non-convergence through the command line and Design.solve on several ranks and through
global_opt.

Designs: tests/data/background_nonlinear_3d/cases.json (the coarse order-1 meshes of the background-and-iron tests,
seconds per solve) and G0's iron3d_order1. References, independent of the code under test: the ellipsoid closed form
(benchmarks/nonlinear_magnetic_reference.py), the knee law's piecewise-constant permeabilities, the gauge-free solve
(AXMP_GAUGE=0 with AMS's singular mode, the reference of tests/test_3d.py and benchmarks/gauge_bias_3d.py), the same
design with every drive scaled, the iron mass of the same mesh, and the stated rule of the automatic continuation.
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess

import pytest

import axionmultiphysics as axmp

import _mpi_launch
import _newton_cases as N

pytestmark = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")
SLOW = bool(os.environ.get("AXMP_SLOW"))
MPI = bool(os.environ.get("AXMP_MPI"))
slow = pytest.mark.skipif(not SLOW, reason="several 3D solves; set AXMP_SLOW=1")
mpi = pytest.mark.skipif(not MPI, reason="starts several MPI ranks; set AXMP_MPI=1")
GAUGE_FREE = {"AXMP_GAUGE": "0", "AXMP_AMS_SINGULAR": "1"}
GAUGE_POINTS = {"cavity": (0.0, 0.0, 0.0), "wall": (0.135, 0.0, 0.0), "outside": (0.0, 0.0, 0.25)}
SPHERE_POINTS = {"centre": (0.0, 0.0, 0.0), "x": (0.03, 0.0, 0.0), "z": (0.0, 0.0, 0.03), "out_z": (0.0, 0.0, 0.2),
                 "out_x": (0.2, 0.0, 0.0)}
SC_POINTS = [(0.0, 0.0, 0.18), (0.02, 0.0, 0.18), (0.0, -0.02, 0.2), (0.0, 0.0, 0.16)]

# Tolerances. Two converged solves agree to the stopping tolerance (relative residual 1e-10) times the conditioning,
# not to round-off (lr7 measured 7.7e-14 and 1.8e-14 because these piecewise-linear laws end Newton exactly once the
# active set is right; another platform or a looser inexact Newton need not). Their teeth: a stage left at another
# drive factor, or a drive not scaled with the factor, changes the compared fields and merits at 1e-3 or more.
TOL_SAME_SOLUTION = 1e-8     # fields of two converged solves: a hundred times the residual tolerance
TOL_MERIT_STAGE = 1e-10      # a converged stage's merit against the scaled design's (second order in the residual)
TOL_SPHERE_COARSE = 0.045    # the fast sphere's bound of tests/test_background_nonlinear_3d.py (measured 2.97 % on its stub): B_mean against 2.332 T
TOL_VOLUME = 1e-9            # statistics' volume against the iron mass / density (the same elements; round-off)
GAUGE_REDUCTION = 0.05       # the refresh removes at least 95 % of the bias it measures (argued: section 7)
GAUGE_BIAS_FLOOR = 1e-6      # the case is meaningful: at kappa 1e-10 the unrefreshed bias is above this (measured: 3.7e-6)


# ------------------------------------------------------------------------------------------------------ helpers
_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("newton_3d")

    def run(doc: dict, env: dict | None = None, ranks: int = 1):
        key = (json.dumps(doc, sort_keys=True), tuple(sorted((env or {}).items())), ranks)
        if key not in _SOLVED:
            old = {k: os.environ.get(k) for k in (env or {})}
            os.environ.update(env or {})
            try:
                _SOLVED[key] = axmp.Design(doc).solve(root / f"s{len(_SOLVED)}", verbose=0, mpi_ranks=ranks)
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        return _SOLVED[key]

    return run


def sphere(**static) -> dict:
    d = N.case_3d("sphere_knee_1_coarse")
    return N.with_solver(d, **static) if static else d


def check_record_3d(res) -> dict:
    """The Newton record of a 3D iron solve: the Armijo search with the history's invariants on a converged main
    stage, the initial guess, the totals over continuation and refresh stages, the refresh record."""
    nl = N.nonlinear(res)
    assert nl["line_search"] == "armijo", nl
    assert nl["initial_guess"] in ("transparent", "linear", "secant_background"), nl
    h = nl["history"]
    assert len(h) == nl["newton_iterations"], nl
    for k, e in enumerate(h):
        assert e["iter"] == k and e["slope_J"] < 0, e
        if e["accepted_by"] == "merit":
            assert e["step"] == 2.0 ** -e["halvings"], e
            assert e["merit_after_J"] <= e["merit_J"] + 1e-4 * e["step"] * e["slope_J"], e
        elif e["accepted_by"] == "residual":
            assert e["step"] == 2.0 ** -e["halvings"], e
            assert abs(e["merit_after_J"] - e["merit_J"]) <= e["roundoff_J"], e
        else:   # the collapse: no trial qualified, the iterate is kept
            assert e["accepted_by"] == "none" and e["step"] == 0.0 and k == len(h) - 1, e
            assert nl["reason"] == "line_search_collapsed", nl
        if k > 0:
            assert e["merit_J"] == pytest.approx(h[k - 1]["merit_after_J"], rel=1e-13, abs=1e-300), (k, e)
    if nl["converged"]:
        assert "reason" not in nl and nl["relative_residual"] < 1e-9, nl
    else:
        assert nl["reason"] in N.REASONS, nl
    g = nl["gauge_refresh"]
    assert {"max_stages", "target", "stages"} <= set(g), g
    assert 0 <= len(g["stages"]) <= g["max_stages"] <= 3, g
    total = (nl["continuation"]["newton_iterations"] if "continuation" in nl else nl["newton_iterations"]) + \
        sum(s["newton_iterations"] for s in g["stages"])
    assert nl["total_newton_iterations"] == total, nl
    if "continuation" in nl:
        c = nl["continuation"]
        assert sum(s["newton_iterations"] for s in c["steps"]) == c["newton_iterations"], c
        assert c["steps"][-1]["newton_iterations"] == nl["newton_iterations"], c
        for s in c["steps"]:
            assert s["converged"] == (s["reason"] == "converged") and math.isfinite(s["merit_J"]), s
    return nl


def check_refresh(nl: dict, refreshed: bool = True) -> dict:
    """The proximal gauge refresh's record: when it ran, at most its stages, each reporting its B change (null with
    its reason when nothing could be measured) and the norm of u's gradient part. A design with a background and a
    law stops on the one-solve estimate of the bias that remains after each stage (at most the threshold 1e-6), which
    is the record's estimate and static.nonlinear.gauge's; one without measures the same estimate after each stage
    over its regions and patches (a shielded volume's bias, which the global B change cannot see) and stops when it is
    below 1e-7: the record's estimate."""
    g = nl["gauge_refresh"]
    if not refreshed:
        assert g["stages"] == [] and nl["gauge_bias_estimate"] is None and "started_by" not in g, g
        return g
    with_bg = "gauge" in nl
    target = N.GAUGE_THRESHOLD if with_bg else N.GAUGE_TARGET
    assert g["target"] == target and 1 <= len(g["stages"]) <= g["max_stages"] <= 3, g
    assert g["started_by"] and g["measure"], g
    for k, s in enumerate(g["stages"]):
        assert {"newton_iterations", "relative_residual", "B_change", "gradient_part_norm", "seconds"} <= set(s), s
        assert 0.0 <= s["gradient_part_norm"] <= 1.0, s
        if s["B_change"] is None:   # nothing measured: the stage did not converge, or started below resolution
            assert s["reason"] and k == len(g["stages"]) - 1, g
            continue
        assert math.isfinite(s["B_change"]) and s["B_change"] >= 0 and s["relative_residual"] < 1e-9, s
        assert math.isfinite(s["estimated_relative_bias"]) and s["estimated_relative_bias"] >= 0, s
        measure = s["estimated_relative_bias"]
        if k < len(g["stages"]) - 1:
            assert measure > target, (k, g)      # it stopped at the first stage whose measure is below the target
    last = g["stages"][-1]
    if last["B_change"] is None:
        if with_bg:
            assert g["gauge_bias_estimate"] == nl["gauge"]["estimated_relative_bias"], (g, nl["gauge"])
        else:
            assert g["gauge_bias_estimate"] is None, g
        return g
    if with_bg:
        assert nl["gauge_bias_estimate"] == g["gauge_bias_estimate"] == last["estimated_relative_bias"] == \
            nl["gauge"]["estimated_relative_bias"], (nl["gauge_bias_estimate"], g, nl["gauge"])
        assert "K_T du = -M_eps (u_k - u_(k-1))" in nl["gauge"]["method"], nl["gauge"]["method"]
    else:
        assert nl["gauge_bias_estimate"] == g["gauge_bias_estimate"] == last["estimated_relative_bias"], (nl, g)
    if len(g["stages"]) < g["max_stages"]:
        assert g["gauge_bias_estimate"] <= target, g
    return g


def gauge_warnings(res) -> list:
    return [f for f in res.data.get("findings", []) if f.get("code") == "static.gauge_bias"]


# =========================================================================== 1. grammar and parse-time refusals
def test_zero_initial_guess_is_refused_in_3d(tmp_path):
    """The zero start is the axisymmetric engine's; in 3D the starts keep the bodies' offsets."""
    code, out = N.validate(sphere(initial_guess="zero"), tmp_path)
    assert code == 1 and out["where"] == "/solver/static/initial_guess", out
    for g in ("transparent", "linear", "secant_background"):
        code, out = N.validate(sphere(initial_guess=g, gauge_refresh=2), tmp_path, g)
        assert code == 0 and out["ok"], (g, out)
    for bad in (4, -1, "always", 1.5):
        code, out = N.validate(sphere(gauge_refresh=bad), tmp_path, "gr")
        assert code == 1 and out["where"] == "/solver/static/gauge_refresh", (bad, out)


def circuit_3d() -> dict:
    d = N.g0_design("iron3d_order1")
    d["regions"].append({"name": "loop", "solid": {"revolve": {"profile": {"rect": {"r": [0.7, 0.72],
                                                                                         "z": [0.25, 0.27]}}}},
                         "material": "winding"})
    d["windings"].append({"name": "loop", "region": "loop", "type": "azimuthal", "turns": 10, "circuit": "pc"})
    d["circuits"] = [{"name": "pc", "type": "persistent", "flux_linkage": 0}]
    return d


def test_circuits_with_nonlinear_iron_in_3d_are_refused_at_validate(tmp_path):
    """A combination the document decides (3D, a persistent circuit, a region of iron) is refused by validate, resolve,
    mesh and Design.validate with code route.not_implemented at /circuits; it failed only at solve before."""
    d = circuit_3d()
    code, out = N.validate(d, tmp_path)
    assert code == 1 and out.get("code") == "route.not_implemented" and out["where"] == "/circuits", out
    p = N.run_cli(["resolve", N.write_doc(d, tmp_path / "r.json")])
    assert p.returncode == 1 and json.loads(p.stdout).get("code") == "route.not_implemented", p.stdout[-400:]
    p = N.run_cli(["mesh", N.write_doc(d, tmp_path / "m.json"), "-o", tmp_path / "mesh"])
    assert p.returncode == 1 and json.loads(p.stdout).get("code") == "route.not_implemented", p.stdout[-400:]
    assert not list((tmp_path / "mesh").glob("*.msh"))
    with pytest.raises(axmp.AxionMultiPhysicsError) as ei:
        axmp.Design(d).validate()
    assert getattr(ei.value, "code", None) == "route.not_implemented"
    lin = copy.deepcopy(d)
    lin["regions"][0]["material"] = "lin"
    lin["materials"] = {"lin": {"kind": "linear", "mu_r": 100.0}}
    code, out = N.validate(lin, tmp_path, "lin")
    assert code == 0 and out["ok"], out                      # linear iron with a circuit solves, as before


def test_bilinear_grid_with_nonlinear_iron_is_refused_at_validate_3d(tmp_path):
    d = N.case_3d("bilinear_knee")
    code, out = N.validate(d, tmp_path)
    assert code == 1 and out.get("code") == "background.bilinear_grid", out
    assert out["where"] == "/background/interpolation", out


# ================================================================================ 2. reasons in 3D
def test_iteration_cap(solve):
    res = solve(sphere(max_iterations=1, continuation=N.no_continuation()))
    nl = check_record_3d(res)
    assert not nl["converged"] and nl["reason"] == "iteration_cap" and nl["newton_iterations"] == 1, nl
    assert nl["gauge_refresh"]["stages"] == [], nl     # nothing to refresh: the solve did not converge
    N.assert_marked_not_converged(res.data, "iteration_cap")
    assert res.status == "not_converged" and res.reason == "iteration_cap"


def test_line_search_collapse(solve):
    """The merit-sign fault: collapse at iteration 0 (the transparent start of a background-only drive is u = 0,
    where the merit is 0 and its round-off slack 0), the failing directional-derivative check, no continuation."""
    base = check_record_3d(solve(sphere()))
    h0 = base["history"][0]
    assert h0["step"] == 1.0 and h0["merit_after_J"] < h0["merit_J"] - 1e9 * h0["roundoff_J"], h0   # precondition
    res = solve(sphere(), env={N.FAULT: "merit_sign"})
    nl = check_record_3d(res)
    assert not nl["converged"] and nl["reason"] == "line_search_collapsed" and nl["newton_iterations"] == 1, nl
    chk = nl["directional_derivative_check"]
    assert chk["passed"] is False and chk["relative_difference"] == pytest.approx(2.0, abs=1e-6), chk
    assert chk["units"] == "J" and chk["slope"] < 0 and chk["finite_difference_slope"] > 0, chk
    assert chk["conclusive"] is True and chk["roundoff"] >= 0, chk
    assert "continuation" not in nl, nl
    N.assert_marked_not_converged(res.data, "line_search_collapsed")
    N.assert_hook_noted(res.data, "merit_sign")


def test_linear_solve_failures(solve):
    """A failed linear solve ends the stage: in Newton iteration 1 (test hook: the iterate of iteration 0 is kept),
    and in the initial guess's solve (AXMP_SOLVER_MAXIT=2: the PCG of every solve stops short; no Newton iteration)."""
    res = solve(sphere(), env={N.FAULT: "linear_solve:1"})
    nl = check_record_3d(res)
    assert nl["reason"] == "linear_solve_failed" and nl["newton_iterations"] == 1 and "continuation" not in nl, nl
    N.assert_marked_not_converged(res.data, "linear_solve_failed")
    res = solve(sphere(), env={"AXMP_SOLVER_MAXIT": "2"})
    nl = N.nonlinear(res)
    assert nl["converged"] is False and nl["reason"] == "linear_solve_failed" and nl["newton_iterations"] == 0, nl
    N.assert_marked_not_converged(res.data, "linear_solve_failed")


def test_a_non_finite_residual_is_a_reason(solve):
    res = solve(sphere(), env={N.FAULT: "nonfinite:1"})
    nl = check_record_3d(res)
    assert nl["reason"] == "law_not_finite" and nl["newton_iterations"] == 1 and "continuation" not in nl, nl
    s = res.sample([0.0, 0.03], [0.0, 0.0], [0.0, 0.0])
    assert all(math.isfinite(v) for k in ("Bx", "By", "Bz") for v in s[k]), s
    N.assert_marked_not_converged(res.data, "law_not_finite")


@slow
def test_iteration_cap_converges_through_continuation_3d(solve):
    """The table-law shell in a gradient background with a cap below what the full drive needs: the automatic
    continuation reaches the full drive, says so, and gives the uncapped solution. The cap: the last iteration count
    after which the relative residual is still above PROGRESS_RESIDUAL (1e-4), so that the capped stage is not
    extended."""
    d = N.case_3d("shell_table_gradient_coarse")
    full = solve(d)
    nf = check_record_3d(full)
    n_full = nf["newton_iterations"]
    assert nf["converged"] and n_full >= 6, nf      # precondition (measured: 9 iterations)
    cap = max(k for k, e in enumerate(nf["history"]) if e["relative_residual"] > N.PROGRESS_RESIDUAL)
    assert cap >= 3, (cap, nf["history"])
    res = solve(N.with_solver(d, max_iterations=cap))
    nl = check_record_3d(res)
    assert nl["converged"], nl
    c = nl["continuation"]
    assert c["mode"] == "auto" and c["started_after"] == "iteration_cap" and c["reached_factor"] == 1.0, c
    assert c["steps"][0]["newton_iterations"] == cap and c["steps"][0]["relative_residual"] > N.PROGRESS_RESIDUAL
    want, end = N.replay_schedule(c["steps"])
    assert [(s["factor"], s["from_factor"]) for s in c["steps"]] == want and end == "converged", c["steps"]
    assert any(w.startswith(N.CONTINUATION_NOTE) for w in res.data["warnings"]), res.data["warnings"]
    pts = {"c": (0.0, 0.0, 0.0), "p": (0.0, 0.0, 0.04), "w": (0.135, 0.0, 0.0), "o": (0.0, 0.0, 0.25)}
    diff = N.largest_difference(N.sample_3d(res, pts), N.sample_3d(full, pts))
    print("3D continuation", [(s["factor"], s["reason"], s["newton_iterations"]) for s in c["steps"]], diff)
    assert diff < TOL_SAME_SOLUTION


OPEN_CYLINDER = {
    "schema": "axionmultiphysics.design/1", "name": "open_cylinder", "symmetry": "3d",
    "description": "an open cylindrical shield of a knee law, its axis along a uniform background",
    "materials": {"fe": {"kind": "iron", "bh": "knee", "mu_r": 5e4, "B_sat": 1.5}},
    "regions": [{"name": "shell", "solid": {"revolve": {"profile": {"rect": {"r": [0.10, 0.11], "z": [-0.25, 0.25]}}}},
                 "material": "fe"}],
    "background": {"type": "uniform", "Bz": 0.05}, "mesh": {"size": 0.12, "surface_size": 0.03, "order": 1}}


@slow
def test_open_cylinder_at_its_knee_is_extended_not_continued(solve):
    """An open cylindrical shield (r 0.10 to 0.11 m, |z| <= 0.25 m) of a knee law (mu_r 5e4, B_sat 1.5 T) along a
    uniform 0.05 T: the wall reaches the knee. The plain solve needs 42 Newton iterations, two beyond the default cap
    of 40 (measured on lr7 with continuation off and a cap of 150): its residual is not monotone while the merit falls
    at every iteration and the Armijo steps shrink to 1/2048, the last active-set changes at the knee before the
    finite termination of a piecewise-linear law. At the cap its relative residual is 2.2e-7, so the stage is still
    progressing: it is extended once from its own iterate and converges there, without the continuation (which took
    172 iterations on this design before the extension existed). The exact iteration (`"tolerance": "fixed"`): with the
    default inexact steps the design converges within the cap, in one stage."""
    d = copy.deepcopy(OPEN_CYLINDER)
    d.setdefault("solver", {}).setdefault("static", {})["linear"] = {"tolerance": "fixed"}
    res = solve(d)
    nl = check_record_3d(res)
    c = nl["continuation"]
    print("open cylinder", [(s["factor"], s["from_factor"], s.get("extension", False), s["reason"],
                             s["newton_iterations"], s["relative_residual"]) for s in c["steps"]])
    st = c["steps"]
    assert nl["converged"] and c["started_after"] is None and c["reached_factor"] == 1.0, c
    assert [(s["factor"], s["from_factor"], s.get("extension", False), s["reason"]) for s in st] == \
        [(1.0, 0.0, False, "iteration_cap"), (1.0, 0.0, True, "converged")], st
    assert st[0]["newton_iterations"] == 40 and st[0]["relative_residual"] <= N.PROGRESS_RESIDUAL, st[0]
    want, end = N.replay_schedule(st)
    assert [(s["factor"], s["from_factor"]) for s in st] == want and end == "converged", st
    assert not any(w.startswith(N.CONTINUATION_NOTE) for w in res.data["warnings"]), res.data["warnings"]
    wall = nl["regions"]["shell"]
    assert wall["B_max_T"] > 1.5 and 0.0 < wall["saturated_fraction"] < 1.0, wall   # across the knee
    N.assert_not_marked(res.data)


def test_a_solve_ending_at_a_partial_factor_writes_that_factor_3d(solve):
    """The schedule [0.5, 1] with cap 1 on the coarse knee sphere in 1 T: the first stage is capped and nothing is
    accepted, so the written state is that stage's iterate at half the drive (static.nonlinear.state_factor 0.5), the
    background included at that factor: the same fields as the design in 0.5 T with the same cap and one stage. Before,
    the full background was added to the half drive's reaction (measured: 1.8621 T at the centre against 1.3621 T)."""
    res = solve(sphere(max_iterations=1, continuation={"scale": "sources", "factors": [0.5, 1.0]}))
    nl = check_record_3d(res)
    assert nl["reason"] == "iteration_cap" and nl["state_factor"] == 0.5, nl
    assert nl["continuation"]["reached_factor"] == 0.0 and len(nl["continuation"]["steps"]) == 1, nl
    N.assert_marked_not_converged(res.data, "iteration_cap")
    d = sphere(max_iterations=1, continuation=N.no_continuation())
    d["background"]["Bz"] = 0.5 * d["background"]["Bz"]
    half = solve(d)
    assert check_record_3d(half)["state_factor"] == 1.0
    a, b = N.sample_3d(res, SPHERE_POINTS), N.sample_3d(half, SPHERE_POINTS)
    diff = N.largest_difference(a, b)
    print("3D partial factor 0.5:", a["centre"], b["centre"], a["out_z"], "difference", diff)
    assert diff < TOL_SAME_SOLUTION, diff
    s1, s2 = nl["regions"]["ball"], N.nonlinear(half)["regions"]["ball"]
    assert s1["B_max_T"] == pytest.approx(s2["B_max_T"], rel=TOL_SAME_SOLUTION), (s1, s2)


@mpi
def test_a_partial_factor_state_is_sampled_at_its_factor_on_several_ranks(solve):
    """On several ranks Design.solve loads the saved fields (Model3D::load): the background is added at the saved
    state's factor (static.nonlinear.state_factor 0.5 for the schedule [0.5, 1] with cap 1 on the coarse knee
    sphere), so the sampled fields equal the one-rank solve's (to the partition's round-off), not the reaction at half
    the drive plus the full background."""
    d = sphere(max_iterations=1, continuation={"scale": "sources", "factors": [0.5, 1.0]})
    one, two = solve(d), solve(d, ranks=2)
    assert two.data["mesh"]["mpi_ranks"] == 2 and N.nonlinear(two)["state_factor"] == 0.5, N.nonlinear(two)
    diff = N.largest_difference(N.sample_3d(two, SPHERE_POINTS), N.sample_3d(one, SPHERE_POINTS))
    print("partial factor on two ranks: difference from one rank", diff)
    assert diff < TOL_SAME_SOLUTION, diff


def test_marks_keep_the_full_wave_status(solve):
    """A non-converged 3D iron design with a full-wave sweep (the harness's knee-law cylinder next to a slit pickup
    ring, capped at one Newton iteration from the transparent start, continuation off): the full wave keeps its own
    status ("provisional", which a rejected sweep would turn into "provisional_rejected") and carries the static
    solve's mark as static_status (its magnetic source is the static field); the other derived blocks carry status."""
    d = json.loads((N.ROOT / "tests" / "data" / "fullwave3d_magnetic.json").read_text())
    # the transparent start: from the linear guess this iron (below its knee) is solved before the first step
    res = solve(N.with_solver(d, max_iterations=1, continuation=N.no_continuation(), initial_guess="transparent"))
    fw = res.data["fullwave"]
    assert fw["status"].startswith("provisional") and fw["static_status"] == "not_converged", \
        {k: fw.get(k) for k in ("status", "static_status")}
    N.assert_marked_not_converged(res.data, "iteration_cap")
    assert res.data["coupling"]["status"] == "not_converged"


def test_continuation_scales_the_body_offsets(solve):
    """Section 4.3: a stage at factor f solves the design with every drive times f, the superconducting body's
    offsets -f Pi(A_bg) included. The schedule [0.5, 1] on a superconducting sphere next to saturating iron in 1 T:
    stage 0's converged merit is that of the design in 0.5 T, stage 1's that of the design in 1 T; the field inside the
    superconductor vanishes at the end."""
    base = N.case_3d("sc_next_to_iron")
    one = N.with_solver(base, continuation=N.no_continuation())
    half = copy.deepcopy(one)
    half["background"]["Bz"] = 0.5 * base["background"]["Bz"]
    res = solve(N.with_solver(base, continuation={"scale": "sources", "factors": [0.5, 1.0]}))
    nl = check_record_3d(res)
    assert nl["converged"], nl
    st = nl["continuation"]["steps"]
    assert [(s["factor"], s["from_factor"], s["reason"]) for s in st] == [(0.5, 0.0, "converged"),
                                                                          (1.0, 0.5, "converged")], st
    m_half = check_record_3d(solve(half))["continuation"]["steps"][0]["merit_J"]
    m_one = check_record_3d(solve(one))["continuation"]["steps"][0]["merit_J"]
    print("stage merits", st[0]["merit_J"], m_half, st[1]["merit_J"], m_one)
    assert st[0]["merit_J"] == pytest.approx(m_half, rel=TOL_MERIT_STAGE)
    assert st[1]["merit_J"] == pytest.approx(m_one, rel=TOL_MERIT_STAGE)
    assert abs(m_half - m_one) > 1e-3 * abs(m_one)
    s = res.sample([p[0] for p in SC_POINTS], [p[1] for p in SC_POINTS], [p[2] for p in SC_POINTS])
    assert max(abs(v) for k in ("Bx", "By", "Bz") for v in s[k]) < 1e-6, s


def test_initial_guesses_3d(solve):
    """The reduced 3D subset of the strategy matrix: the saturating sphere from each 3D initial guess converges to one
    solution, and the guess is honoured (the first relative residuals differ)."""
    runs = {g: solve(sphere(initial_guess=g)) for g in ("transparent", "linear", "secant_background")}
    ref = N.sample_3d(runs["transparent"], SPHERE_POINTS)
    r0 = {}
    for g, res in runs.items():
        nl = check_record_3d(res)
        assert nl["converged"] and nl["initial_guess"] == g, nl
        diff = N.largest_difference(N.sample_3d(res, SPHERE_POINTS), ref)
        r0[g] = nl["history"][0]["relative_residual"]
        print(g, nl["newton_iterations"], diff)
        assert diff < TOL_SAME_SOLUTION, (g, diff)
    for g in ("linear", "secant_background"):
        assert abs(r0[g] - r0["transparent"]) > 1e-6 * r0["transparent"], r0
    assert check_record_3d(solve(sphere()))["initial_guess"] == "transparent"     # the default with a background


# ====================================================================== 3. the Armijo search for every iron design
def _net_currents(bodies) -> list:
    """Every net_current_A in the static bodies' record."""
    out = []
    if isinstance(bodies, dict):
        for k, v in bodies.items():
            out += [v] if k == "net_current_A" else _net_currents(v)
    elif isinstance(bodies, list):
        for v in bodies:
            out += _net_currents(v)
    return out


def test_armijo_with_a_prescribed_net_current_next_to_iron(solve):
    """The step projection with a free master: a superconducting ring with a prescribed net current (1e5 A, its lift
    on the essential DOFs moves with the step) next to a knee-law ball that a winding (4e5 ampere-turns) drives into
    saturation, no background. Every accepted step satisfies the sufficient decrease or the round-off clause with a
    negative slope (check_record_3d), the solve converges, and the ring carries its prescribed current. (Without the
    winding the residual's reference, the load's size, would be zero: a design driven only by prescribed currents has
    no relative residual to test.)"""
    I = 1e5
    d = {"schema": "axionmultiphysics.design/1", "name": "net_current_next_to_iron", "symmetry": "3d",
         "description": "a superconducting ring with a prescribed net current next to a knee-law ball and a winding",
         "materials": {"fe": {"kind": "iron", "bh": "knee", "mu_r": 1000.0, "B_sat": 2.0}},
         "regions": [{"name": "ball", "solid": {"sphere": {"center": [0.0, 0.0, 0.0], "radius": 0.08}}, "material": "fe"},
                     {"name": "ring", "solid": {"revolve": {"profile": {"rect": {"r": [0.12, 0.14], "z": [0.10, 0.13]}}}},
                      "material": "nb"},
                     {"name": "coil", "solid": {"revolve": {"profile": {"rect": {"r": [0.20, 0.22], "z": [-0.1, 0.1]}}}},
                      "material": "winding"}],
         "windings": [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 4e5}],
         "superconductors": [{"body": "ring", "azimuthal": {"net_current": I}}],
         "mesh": {"size": 0.12, "surface_size": 0.03, "order": 1}}
    res = solve(d)
    nl = check_record_3d(res)
    print("net current next to iron:", nl["newton_iterations"], [(e["accepted_by"], e["step"], e["slope_J"])
                                                                 for e in nl["history"]])
    assert nl["converged"] and nl["initial_guess"] == "linear", nl
    assert all(e["accepted_by"] in ("merit", "residual") for e in nl["history"]), nl["history"]
    assert nl["newton_iterations"] >= 3 and nl["regions"]["ball"]["saturated_fraction"] > 0.0, nl   # premise
    currents = _net_currents(res.data["static"]["bodies"])
    assert any(c == pytest.approx(I, rel=1e-6) for c in currents), currents
    N.assert_not_marked(res.data)


def test_a_design_driven_only_by_a_prescribed_net_current_has_a_relative_residual(solve):
    """Without a winding and a background the load is zero, so the residual's reference is the load that the bodies'
    values put on the free DOFs through the linear operator: the ring with a prescribed net current (1e6 A) next to the
    knee-law ball alone. Its relative residuals are relative (the first one below 1, the last below the stopping
    residual 1e-10: the stage stops on its residual), the solve converges and the ring carries its current."""
    I = 1e6
    d = {"schema": "axionmultiphysics.design/1", "name": "net_current_only", "symmetry": "3d",
         "description": "a superconducting ring with a prescribed net current next to a knee-law ball, nothing else",
         "materials": {"fe": {"kind": "iron", "bh": "knee", "mu_r": 1000.0, "B_sat": 2.0}},
         "regions": [{"name": "ball", "solid": {"sphere": {"center": [0.0, 0.0, 0.0], "radius": 0.08}}, "material": "fe"},
                     {"name": "ring", "solid": {"revolve": {"profile": {"rect": {"r": [0.12, 0.14], "z": [0.10, 0.13]}}}},
                      "material": "nb"}],
         "superconductors": [{"body": "ring", "azimuthal": {"net_current": I}}],
         "mesh": {"size": 0.12, "surface_size": 0.03, "order": 1}}
    res = solve(N.with_solver(d))
    nl = check_record_3d(res)
    h = nl["history"]
    print("net current only:", nl["relative_residual"], [e["relative_residual"] for e in h])
    assert nl["converged"] and len(h) >= 2, nl                                # premise: Newton has work to do
    assert 0 < h[0]["relative_residual"] < 1 and nl["relative_residual"] < 1e-10, (h[0], nl["relative_residual"])
    currents = _net_currents(res.data["static"]["bodies"])
    assert any(c == pytest.approx(I, rel=1e-6) for c in currents), currents
    N.assert_not_marked(res.data)


def test_armijo_for_every_iron_design(solve):
    """A declared change: an iron design without a background uses the Armijo search; every
    accepted step satisfies the sufficient decrease or the round-off clause (check_record_3d); the default initial
    guess without a background stays `linear` (today's start)."""
    for d in (N.case_3d("iron_no_background"), N.g0_design("iron3d_order1")):
        res = solve(d)
        nl = check_record_3d(res)
        assert nl["converged"] and nl["initial_guess"] == "linear", nl
        assert all(e["accepted_by"] in ("merit", "residual") for e in nl["history"]), nl["history"]
        N.assert_not_marked(res.data)


# ====================================================================== 4. the proximal gauge refresh
@slow
def test_gauge_refresh_removes_the_bias(solve):
    """On the gauge tests' shell of initial mu_r 5e4 at kappa = 1e-10 (a hundred times the default, so that the bias, about
    3e-6 of the cavity field, is far above the threshold), the refresh asked for (gauge_refresh 3) moves the field to
    the gauge-free solve's: its remaining bias is at most GAUGE_REDUCTION of the unrefreshed one. A stage is iterated
    Tikhonov regularization: its source is M_eps times the previous bias instead of M_eps u, so it multiplies the bias
    by about the bias's own relative size (measured: 2.8e-6 to 6.8e-12 after one stage; the 2e-8 left against the
    default gauge-free reference is that reference's own error). With the refresh forbidden the coded warning
    static.gauge_bias reports the bias; with it, no warning (the estimate after the stage measures the bias that
    remains)."""
    d = N.case_3d("gauge_shell_mu50000")
    ref = N.sample_3d(solve(d, GAUGE_FREE), GAUGE_POINTS)
    env = {"AXMP_GAUGE": "1e-10"}
    on, off = solve(N.with_solver(d, gauge_refresh=3), env), solve(N.with_solver(d, gauge_refresh=0), env)
    g = check_refresh(check_record_3d(on))
    check_refresh(check_record_3d(off), refreshed=False)
    bias_on = N.largest_relative_difference(N.sample_3d(on, GAUGE_POINTS), ref)
    bias_off = N.largest_relative_difference(N.sample_3d(off, GAUGE_POINTS), ref)
    print("gauge refresh: stages", [(s["B_change"], s.get("estimated_relative_bias"), s["gradient_part_norm"],
                                     s["newton_iterations"]) for s in g["stages"]], "bias on", bias_on, "off", bias_off)
    assert bias_off > GAUGE_BIAS_FLOOR, bias_off
    assert bias_on < GAUGE_REDUCTION * bias_off, (bias_on, bias_off)
    assert not gauge_warnings(on), gauge_warnings(on)
    assert len(gauge_warnings(off)) == 1, off.data.get("findings")


def test_a_refresh_stage_leaves_no_warning(solve):
    """After one refresh stage the estimate is the bias that remains (the same one solve with the last stage's change
    of u in place of u), not the bias the stage removed: one stage on the nested shells at the default kappa (shielding
    about 6e6, estimate 2.3e-5 before the stage) and on the single shell at kappa 1e-10 (2.8e-6) leaves no
    static.gauge_bias warning, and the estimate falls far below the threshold (measured against a converged reference:
    one stage leaves a few 1e-9 on the nested shells, 7e-12 on the single shell)."""
    cases = [("nested shells", N.nested_shells(), {}), ("single shell", N.case_3d("gauge_shell_mu50000"),
                                                        {"AXMP_GAUGE": "1e-10"})]
    for name, d, env in cases:
        before = N.nonlinear(solve(N.with_solver(d, gauge_refresh=0), env))["gauge"]["estimated_relative_bias"]
        res = solve(N.with_solver(d, gauge_refresh=1), env)
        nl = check_record_3d(res)
        g = check_refresh(nl)
        after = nl["gauge"]["estimated_relative_bias"]
        print(name, "estimate before", before, "after one stage", after, "B_change", g["stages"][0]["B_change"])
        assert before > N.GAUGE_THRESHOLD, (name, before)          # premise: the case warns without the refresh
        assert len(g["stages"]) == 1 and after < 1e-2 * N.GAUGE_THRESHOLD, (name, g, after)
        assert not gauge_warnings(res), (name, gauge_warnings(res))


def test_automatic_refresh_above_the_threshold(solve):
    """The default: where the one-solve estimate exceeds the threshold 1e-6 the refresh runs by itself (up to three
    stages, stopping when the estimate of the bias that remains is at most the threshold) instead of only warning:
    the nested shells at the default kappa and the single shell at kappa 1e-10 end below the threshold with no
    static.gauge_bias warning; a design whose estimate is below the threshold is not refreshed (its results are those
    of a solve with the refresh forbidden, to the last bit)."""
    for name, d, env in [("nested shells", N.nested_shells(), {}),
                         ("single shell", N.case_3d("gauge_shell_mu50000"), {"AXMP_GAUGE": "1e-10"})]:
        res = solve(d, env)
        nl = check_record_3d(res)
        g = check_refresh(nl)
        print(name, "automatic refresh:", [(s["B_change"], s["estimated_relative_bias"]) for s in g["stages"]])
        assert g["max_stages"] == 3 and g["started_by"].startswith("automatic"), g
        assert nl["gauge"]["estimated_relative_bias"] <= N.GAUGE_THRESHOLD, nl["gauge"]
        assert not gauge_warnings(res), (name, gauge_warnings(res))
    plain, forbidden = solve(sphere()), solve(sphere(gauge_refresh=0))
    check_refresh(N.nonlinear(plain), refreshed=False)
    assert N.nonlinear(plain)["gauge"]["estimated_relative_bias"] < N.GAUGE_THRESHOLD
    a, b = N.sample_3d(plain, SPHERE_POINTS), N.sample_3d(forbidden, SPHERE_POINTS)
    assert a == b, (a, b)


def wound_shell() -> dict:
    """A shielded cavity without a background: the knee shell of the gauge tests' geometry (mu_r 1e3, B_sat 2 T,
    0.12-0.15 m) inside a solenoid winding that drives about 0.3 T at its centre."""
    d = N.case_3d("shell_knee_uniform_coarse")
    d.pop("background")
    d["regions"].append({"name": "coil", "solid": {"revolve": {"profile": {"rect": {"r": [0.25, 0.27],
                                                                                   "z": [-0.35, 0.35]}}}},
                         "material": "winding"})
    d["windings"] = [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 2.0e5}]
    return d


def test_gauge_refresh_without_a_background_measures_the_bias_left(solve):
    """A design without a background measures, after each refresh stage, the bias that remains as a design with one
    does: one more linear solve K_T du = -M_eps (u_k - u_(k-1)), |curl du| / |B_tot| over each region and each patch
    (a shielded cavity's bias is invisible in the change of B over the domain). On the wound shell at kappa 1e-10 the
    stage runs, its estimate is recorded and is the record's, it is below the target (one stage multiplies the bias by
    about the bias itself), and the cavity's field moved by more than the stage's B change over the domain says
    (the reason a global measure cannot stop the refresh; measured: 4.0e-8 at the cavity's centre against a B change
    of 7.3e-9 over the domain, a ratio of 5.4 behind this weak shield, and the estimate after the stage 1.4e-15)."""
    env = {"AXMP_GAUGE": "1e-10"}
    off = solve(N.with_solver(wound_shell(), gauge_refresh=0), env)
    on = solve(N.with_solver(wound_shell(), gauge_refresh=3), env)
    nl = check_record_3d(on)
    g = check_refresh(nl)
    st = g["stages"][0]
    print("wound shell:", [(s["B_change"], s["estimated_relative_bias"], s.get("estimate_region")) for s in g["stages"]])
    assert st["B_change"] is not None and "gauge" not in nl, (st, sorted(nl))
    assert st["estimate_solve"]["converged"] and st["estimate_seconds"] >= 0, st
    assert g["gauge_bias_estimate"] < N.GAUGE_TARGET and len(g["stages"]) == 1, g
    # the estimate is the bias left, not the bias removed: a stage multiplies each mode's bias by about the bias's own
    # relative size (iterated Tikhonov), so what is left is orders below the stage's change (measured 2e-7 of it)
    assert st["estimated_relative_bias"] < 1e-3 * st["B_change"], st
    c_on, c_off = N.sample_3d(on, {"c": (0.0, 0.0, 0.0)})["c"], N.sample_3d(off, {"c": (0.0, 0.0, 0.0)})["c"]
    moved = math.dist(c_on, c_off) / math.hypot(*c_off)
    assert moved > 2 * st["B_change"], (moved, st["B_change"])    # premise: the cavity's change is not seen globally
    assert not gauge_warnings(on), gauge_warnings(on)


def test_gauge_refresh_when_asked_for(solve):
    """The refresh runs for a 3D iron design that asks for it (gauge_refresh 3), with or without a background; without
    the key it does not run on a design whose estimate is below the threshold; `gauge_refresh: 0` forbids it; a
    gauge-free solve has nothing to refresh. An iron design without a background at the default kappa starts its
    stage converged (its proximal shift is below what the linear solves resolve): nothing is measured (B change null,
    with the reason), u is unchanged and there is no warning."""
    res = solve(N.with_solver(N.case_3d("iron_no_background"), gauge_refresh=3))
    g = check_refresh(check_record_3d(res))
    print("iron without a background:", g["stages"])
    assert not gauge_warnings(res)
    check_refresh(check_record_3d(solve(sphere(gauge_refresh=3))))
    check_refresh(check_record_3d(solve(sphere())), refreshed=False)
    check_refresh(check_record_3d(solve(sphere(gauge_refresh=0))), refreshed=False)
    nl = N.nonlinear(solve(sphere(gauge_refresh=3), GAUGE_FREE))
    assert nl["converged"] and nl["gauge_refresh"]["stages"] == [] and nl["gauge_bias_estimate"] is None, nl


# ================================================================================ 5. statistics in 3D
def test_saturation_statistics_3d(solve):
    """The coarse knee sphere in 1 T (closed form B_in = 2.332 T, above the knee by 16 %, the coarse mesh's error
    3 %): every point saturated with differential mu_r exactly 1; the mean field within the fast sphere's bound;
    the volume equals the iron mass over the density of the same elements."""
    res = solve(sphere())
    s = N.nonlinear(res)["regions"]["ball"]
    assert s["saturated_fraction"] == 1.0 and s["beyond_data_fraction"] == 0.0 and s["extrapolated_points"] == 0, s
    assert s["mu_r_differential_min"] == pytest.approx(1.0, rel=1e-9), s
    assert s["mu_r_differential_max"] == pytest.approx(1.0, rel=1e-9), s
    assert s["mu_r_initial"] == pytest.approx(1000.0, rel=1e-12), s
    assert s["B_mean_T"] == pytest.approx(2.332, rel=TOL_SPHERE_COARSE), s
    assert s["B_max_T"] >= s["B_mean_T"] and s["H_max_A_m"] > 0, s
    assert s["volume_m3"] * 7874.0 == pytest.approx(res.data["geometry"]["iron_mass_kg"], rel=TOL_VOLUME), s


@mpi
@slow
def test_statistics_are_reduced_over_ranks(solve):
    """The same statistics on 1 and 2 ranks: maxima, fractions and counts reduce over ranks."""
    s1 = N.nonlinear(solve(sphere()))["regions"]["ball"]
    res = solve(sphere(), ranks=2)
    assert res.data["mesh"]["mpi_ranks"] == 2 and N.nonlinear(res)["ranks_with_iron"] == 2
    s2 = N.nonlinear(res)["regions"]["ball"]
    for k in ("saturated_fraction", "beyond_data_fraction", "extrapolated_points"):
        assert s2[k] == s1[k], (k, s1, s2)
    for k in ("volume_m3", "B_max_T", "B_mean_T", "H_max_A_m", "mu_r_secant_min", "mu_r_secant_max"):
        assert s2[k] == pytest.approx(s1[k], rel=1e-8), (k, s1, s2)


# ================================================================ 6. non-convergence on several ranks; global_opt
CAPPED = dict(max_iterations=1, continuation=N.no_continuation())


@mpi
def test_every_rank_exits_with_status_3(tmp_path):
    """A non-converged 3D solve on three ranks exits with status 3 on every rank (a reduced flag), rank 0 writes
    the status file and the marked results. Each rank's own exit status is captured by a shell around it."""
    if not _mpi_launch.available():
        pytest.skip(_mpi_launch.skip_reason())
    doc = N.write_doc(sphere(**CAPPED), tmp_path / "d.json")
    wd = tmp_path / "run"
    wd.mkdir()
    rank = "${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-${SLURM_PROCID:-0}}}"
    # each wrapper writes its status atomically and leaves only when all three are written (at most 60 s): a launcher
    # stops the other ranks as soon as one exits with a status other than 0 (measured: a status file left empty)
    script = (f'"{N.axmp_exe()}" solve "{doc}" -o "{wd}" -v 0 --status-file "{wd}/status.json"; s=$?; '
              f'echo $s > "{wd}/tmp_exit.{rank}"; mv "{wd}/tmp_exit.{rank}" "{wd}/exit.{rank}"; '
              f'for i in $(seq 600); do [ $(ls "{wd}"/exit.* 2>/dev/null | wc -l) -ge 3 ] && break; sleep 0.1; done; '
              f'exit $s')
    argv = _mpi_launch.command(3) + ["sh", "-c", script]
    p = subprocess.run(argv, capture_output=True, text=True, env=_mpi_launch.environment(argv), timeout=1800)
    exits = {f.name: f.read_text().strip() for f in sorted(wd.glob("exit.*"))}
    print("launcher", p.returncode, "ranks", exits)
    assert sorted(exits) == ["exit.0", "exit.1", "exit.2"], (exits, p.stderr[-800:])
    assert set(exits.values()) == {"3"}, exits
    assert p.returncode != 0
    out = json.loads((wd / "status.json").read_text())
    assert out["ok"] is True and out["status"] == "not_converged" and out["reason"] == "iteration_cap", out
    data = json.loads((wd / "results.json").read_text())
    N.assert_marked_not_converged(data, "iteration_cap")
    assert data["mesh"]["mpi_ranks"] == 3


@mpi
def test_design_solve_on_several_ranks_returns_marked_results(tmp_path):
    """In Python: Design.solve(mpi_ranks=2) of a non-converged design accepts exit status 3 with a status file that
    says so, and returns the loaded results with the status exposed (no exception); a converged solve is unchanged."""
    res = axmp.Design(sphere(**CAPPED)).solve(tmp_path / "nc", verbose=0, mpi_ranks=2)
    assert res.status == "not_converged" and res.converged is False and res.reason == "iteration_cap"
    N.assert_marked_not_converged(res.data, "iteration_cap")
    s = res.sample([0.0], [0.0], [0.0])        # the saved fields are loaded: sampling works
    assert math.isfinite(s["Bz"][0])
    ok = axmp.Design(sphere()).solve(tmp_path / "c", verbose=0, mpi_ranks=2)
    assert ok.status == "converged" and ok.reason is None
    N.assert_not_marked(ok.data)


def test_global_opt_sees_a_non_converged_3d_solve(tmp_path):
    """global_opt treats a non-converged 3D solve as a failed evaluation, naming the reason; a converged one
    passes."""
    from axionmultiphysics import global_opt as G
    task = {"order": 0}
    with pytest.raises(RuntimeError) as ei:
        G._solve(axmp.Design(sphere(**CAPPED)), task, tmp_path / "nc")
    assert "iteration_cap" in str(ei.value) and "converge" in str(ei.value), str(ei.value)
    G._solve(axmp.Design(sphere()), task, tmp_path / "c")
