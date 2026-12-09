"""The cost of the 3D static Newton solve (docs/validation/ams_robustness.md, "Nonlinear static solves"): the options of its
linear solves under `solver.static.linear` (an Eisenstat-Walker tolerance, AMS lagging, AMS on the isotropic secant
operator, FGMRES), with lift solves for free masters kept tight, the descent check of a direction from an inexact
solve, the fallback to fixed-tolerance steps, decisions identical on every rank, the record of the cost, and the study
of docs/validation/ams_robustness.md. The grammar, the rules and the record: docs/design_format.md, "Static nonlinear
solves".

Needs the static Newton solve's options and record of the Newton robustness work (`solver.static`, `static.nonlinear`
with `history`, `regions`, `total_newton_iterations`, the test hook AXMP_TEST_NEWTON_FAULT) and its helpers
tests/_newton_cases.py.

References, independent of the code under test: the solve with the options off (today's solve; a strictly convex
discrete problem has one minimizer, which every converged option must reach), the stated rules of the forcing term and
of lagging (replayed here from the recorded residuals and iteration counts, in Python, from the formulas of the
design format), the prescribed net current of a free master, and the property of PCG started from zero that its own
system's model decreases along its direction at any iteration count.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
from pathlib import Path

import pytest

import axionmultiphysics as axmp

import _newton_cases as N

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import newton_cost_3d as study  # noqa: E402

pytestmark = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")
SLOW = bool(os.environ.get("AXMP_SLOW"))
MPI = bool(os.environ.get("AXMP_MPI"))
slow = pytest.mark.skipif(not SLOW, reason="several 3D solves; set AXMP_SLOW=1")
mpi = pytest.mark.skipif(not MPI, reason="starts several MPI ranks; set AXMP_MPI=1")

SPHERE_POINTS = {"centre": (0.0, 0.0, 0.0), "x": (0.03, 0.0, 0.0), "z": (0.0, 0.0, 0.03), "out_z": (0.0, 0.0, 0.2),
                 "out_x": (0.2, 0.0, 0.0)}
SHELL_POINTS = {"cavity": (0.0, 0.0, 0.0), "wall": (0.135, 0.0, 0.0), "wall_pole": (0.0, 0.0, 0.135),
                "outside": (0.0, 0.0, 0.25)}
RING_POINTS = study.POINTS["ring"]
IRON3D_POINTS = {"core": (0.0, 0.0, 0.0), "core_edge": (0.3, 0.0, 0.1), "gap": (0.47, 0.0, 0.0),
                 "above": (0.0, 0.0, 0.5), "outside": (0.8, 0.0, 0.0)}
RING_TARGET_A = 1e4
RING_MESH = {"size": 0.12, "surface_size": 0.03, "order": 1}

# Tolerances: ten times the value measured on lr7 (MPI build, 1 and 3 ranks) where that is below the ceiling of the
# argument (1e-6, 1e-9, 1e-8, 1e-8)
TOL_SAME_SOLUTION = 1e-6   # the ceiling: measured 1.8e-10 in these tests; in the study two converged runs differ by
                           # up to 1.3e-7 (the smooth law far beyond its knee at mu_r 5e4: the fixed-tolerance run's own
                           # distance to a tightly converged solution, about mu_r times its residual), ten times which is
                           # above it
TOL_MERIT = 5.5e-13        # the converged merit of two solves of one design, relative (measured 5.4e-14), plus four
                           # times the merit's own round-off scale (roundoff_J: 1.7e-12 to 3.7e-12 of the merit on the
                           # 3D iron designs, above the measured agreement)
TOL_LIFT_RESIDUAL = 6e-11  # the true relative residual of a lift solve at the fixed tolerance (measured 5.2e-12)
TOL_NET_CURRENT = 1.2e-12  # the free master's net current against its target, relative (measured 1.1e-13)
LOOSE = 1e-8               # the first Eisenstat-Walker step (tolerance 1e-2) leaves a true residual above this
RES_TOL = 1e-10            # the 3D Newton iteration's stopping residual without newton_rtol

# The forcing term and the lagging rule (cpp/src/newton_inexact.hpp; docs/design_format.md). The engine's eta0 and
# eta_max are 1e-2, not Eisenstat and Walker's 0.5 and 0.9 (measured: with 0.9 the sharp knee at mu_r 5e4 does not
# converge; docs/validation/ams_robustness.md); the record states them (static.nonlinear.linear.forcing).
ETA0, ETA_MAX, GAMMA, ALPHA, THRESHOLD = 1e-2, 1e-2, 0.9, 2.0, 0.1
NEW_ENTRY_KEYS = ("forcing_term", "linear_tolerance", "krylov_iterations", "linear_relative_residual",
                  "descent_retries", "residual_retries", "preconditioner", "lift_solves")
NEW_TOTAL_KEYS = ("tolerance", "preconditioner", "krylov", "lagging", "eta_max", "newton_steps", "ams_setups",
                  "operator_assemblies", "krylov_iterations", "lift_krylov_iterations", "descent_retries",
                  "residual_retries", "lagged_failures", "fallback", "guess", "newton_seconds", "ams_setup_seconds",
                  "krylov_seconds", "assembly_seconds", "line_search_seconds")


# ------------------------------------------------------------------------------------------------------ helpers
_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("newton_cost_3d")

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


def with_linear(doc: dict, linear: dict | None, **static) -> dict:
    """`doc` with solver.static = static (+ linear when not None)."""
    st = copy.deepcopy(static)
    if linear is not None:
        st["linear"] = copy.deepcopy(linear)
    return N.with_solver(doc, **st)


def sphere(linear: dict | None = None, **static) -> dict:
    """The saturating knee sphere of the background tests in 1 T (interior about 2.33 T: the tangent is anisotropic), 5
    Newton iterations."""
    return with_linear(N.case_3d("sphere_knee_1_coarse"), linear, **static)


def gradient_shell(linear: dict | None = None, **static) -> dict:
    """The table-law shell of the background tests in a gradient background: 8 Newton iterations (lagging has steps to
    act on)."""
    return with_linear(N.case_3d("shell_table_gradient_coarse"), linear, **static)


def ring(linear: dict | None = None, **static) -> dict:
    """A superconducting ring with a prescribed net current (a free master) above a saturating knee sphere."""
    return with_linear(study.ring_iron(dict(RING_MESH), RING_TARGET_A), linear, **static)


EW = {"tolerance": "eisenstat_walker"}
FIXED = {"tolerance": "fixed"}   # the exact iteration (the default outside the scope rule)


def positive(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def forcing_term(k: int, res, res_prev, eta_prev, target, eta_min, eta0=ETA0, eta_max=ETA_MAX) -> float:
    """The specified forcing term (Eisenstat and Walker 1996, choice 2; safeguards of Kelley 1995, section 6.3)."""
    if not positive(res):
        return eta_min
    if k == 0 or not positive(res_prev) or not positive(eta_prev):
        eb = eta0
    else:
        ea = GAMMA * (res / res_prev) ** ALPHA
        s = GAMMA * eta_prev ** ALPHA
        eb = max(ea, s) if s > THRESHOLD else ea
    t = target if positive(target) else 0.0
    return max(min(eta_max, max(eb, 0.5 * t / res)), eta_min)


def decades(tol) -> int:
    if not positive(tol):
        return 30
    return max(1, min(30, math.ceil(-math.log10(tol) - 1e-9)))


def replay_forcing(nl: dict, eta_min: float, target: float = RES_TOL):
    """Every entry's forcing term from the recorded residuals and the previous forcing term (exact formula), with the
    first and largest forcing term the record states (solver.static.linear.eta_max)."""
    h = nl["history"]
    fo = nl["linear"]["forcing"]
    for k, e in enumerate(h):
        want = forcing_term(k, e["relative_residual"], h[k - 1]["relative_residual"] if k else None,
                            h[k - 1]["forcing_term"] if k else None, target, eta_min, fo["eta0"], fo["eta_max"])
        assert e["forcing_term"] == pytest.approx(want, rel=1e-12, abs=0), (k, e, want)


def replay_lagging(nl: dict, factor: float):
    """The lagging rule from the recorded counts: build when no hierarchy exists or when the last step's iterations
    per decade exceeded `factor` times those of the step that built the current one (equal is kept); after a failed
    solve on a kept hierarchy (`rebuilt_after_failure`) every later step of the stage builds one. The count of a step
    (`lagging_count`) is its solve on the step's hierarchy at the forcing term (not a failed try, a repeat or retries),
    and at least 10 (a shorter solve has no rate)."""
    built, ref_it, ref_d, last_it, last_d, off = False, 1, 1, 0, 1, False
    for k, e in enumerate(nl["history"]):
        want = factor <= 0 or not built or off or last_it * ref_d > factor * ref_it * last_d
        p = e["preconditioner"]
        if want:
            assert p == "built", (k, e, (ref_it, ref_d, last_it, last_d))
        else:
            assert p in ("reused", "rebuilt_after_failure"), (k, e, (ref_it, ref_d, last_it, last_d))
        d = decades(e["forcing_term"])
        n = e["lagging_count"]
        assert n >= 10, e
        if p != "reused":
            built, ref_it, ref_d = True, n, d
        off = off or p == "rebuilt_after_failure"
        last_it, last_d = n, d


def check_linear_record(res, linear: dict, single_stage: bool = True) -> dict:
    """The record of the options (docs/design_format.md): the totals over the Newton stages, the per-iteration keys,
    and their consistency. Returns static.nonlinear."""
    data = res.data if hasattr(res, "data") else res
    nl = data["static"]["nonlinear"]
    rec = nl["linear"]
    assert set(NEW_TOTAL_KEYS) <= set(rec), sorted(set(NEW_TOTAL_KEYS) - set(rec))
    want = {"preconditioner": "tangent", "krylov": "pcg", "lagging": 0, "eta_max": ETA_MAX}
    want.update(linear)
    if "tolerance" not in linear:   # the default: inexact steps within the scope rule, else the fixed tolerance
        why = default_fixed_because(want, masters=bool(nl["history"] and nl["history"][0]["lift_solves"]))
        want["tolerance"] = "fixed" if why else "eisenstat_walker"
        assert rec["tolerance_source"] == "default" and rec.get("fixed_because") == why, (rec, why)
    else:
        assert rec["tolerance_source"] == "given" and "fixed_because" not in rec, rec
    for k, v in want.items():
        assert rec[k] == v, (k, rec[k], v)
    eta_max = rec["eta_max"]
    assert rec["forcing"]["eta0"] == eta_max == rec["forcing"]["eta_max"], rec["forcing"]
    fallback = rec["fallback"]["solve"] or rec["fallback"]["stages"] > 0   # inexact steps replaced by exact ones
    tight = data["solver"]["options"]["tol"]
    h = nl["history"]
    for k, e in enumerate(h):
        assert set(NEW_ENTRY_KEYS) <= set(e), (k, sorted(set(NEW_ENTRY_KEYS) - set(e)))
        assert e["preconditioner"] in ("built", "reused", "rebuilt_after_failure"), e
        assert isinstance(e["krylov_iterations"], int) and e["krylov_iterations"] >= 0, e
        assert isinstance(e["descent_retries"], int) and e["descent_retries"] >= 0, e
        assert e["linear_tolerance"] <= e["forcing_term"] * (1 + 1e-15), e   # retries only tighten
        if rec["tolerance"] == "fixed" or fallback:   # a fallback's history is its fixed-tolerance attempt's
            assert e["forcing_term"] == tight == e["linear_tolerance"], (e, tight)
        else:
            assert tight <= e["linear_tolerance"] <= eta_max, (e, tight)
            # the true linear residual of the direction's solve is bounded, unless the solve reached the fixed tolerance
            assert e["linear_relative_residual"] <= 0.3 or e["linear_tolerance"] == tight, e
        for ls in e["lift_solves"]:
            assert ls["tolerance"] == tight, (k, ls, tight)
    for k in ("newton_steps", "ams_setups", "operator_assemblies", "krylov_iterations", "lift_krylov_iterations",
              "descent_retries", "residual_retries", "lagged_failures"):
        assert isinstance(rec[k], int) and rec[k] >= 0, (k, rec[k])
    assert rec["newton_steps"] == nl["total_newton_iterations"], (rec, nl["total_newton_iterations"])
    # the guess's solves open the solve log: the guess and one lift solve per free master (measured: the transparent
    # guess of a background-only drive without bodies solves a zero load in 0 iterations)
    n_guess = 1 + (len(h[0]["lift_solves"]) if h else 0)
    assert rec["guess"]["krylov_iterations"] == sum(s["iterations"] for s in data["solver"]["solves"][:n_guess]), \
        (rec["guess"], data["solver"]["solves"][:n_guess])
    assert rec["guess"]["seconds"] >= 0, rec["guess"]
    for k in ("newton_seconds", "ams_setup_seconds", "krylov_seconds", "assembly_seconds", "line_search_seconds"):
        assert rec[k] >= 0, (k, rec[k])
    assert rec["newton_seconds"] >= rec["ams_setup_seconds"] + rec["krylov_seconds"] - 1e-6, rec
    extra = rec["ams_setups"] if rec["preconditioner"] == "secant" else 0
    discarded = rec["fallback"]["discarded_steps"]   # the steps of attempts that a fallback replaced
    assert rec["operator_assemblies"] == rec["newton_steps"] + discarded + extra, rec   # one tangent per step
    if single_stage and fallback:   # the drive's inexact stages, replaced by fixed-tolerance ones
        fb = nl["fallback_to_fixed"]
        assert rec["fallback"]["solve"] and fb["after_iterations"] == discarded, (fb, rec["fallback"])
        assert fb["reason"] != "law_not_finite" and fb["stages"] >= 1, fb
        assert rec["newton_steps"] == len(h) == nl["newton_iterations"], (rec, len(h))
    if single_stage and not fallback:   # every iteration of the solve is in the history
        assert rec["newton_steps"] == len(h) == nl["newton_iterations"], (rec, len(h))
        lift = sum(ls["krylov_iterations"] for e in h for ls in e["lift_solves"])
        assert rec["lift_krylov_iterations"] == lift, rec
        assert rec["krylov_iterations"] == sum(e["krylov_iterations"] for e in h) + lift, rec
        assert rec["descent_retries"] == sum(e["descent_retries"] for e in h), rec
        assert rec["residual_retries"] == sum(e["residual_retries"] for e in h), rec
        assert rec["ams_setups"] == sum(1 for e in h if e["preconditioner"] != "reused"), rec
        assert rec["lagged_failures"] == sum(1 for e in h if e["preconditioner"] == "rebuilt_after_failure"), rec
    if rec["lagging"] == 0:
        assert all(e["preconditioner"] == "built" for e in h), h
    return nl


def default_fixed_because(linear: dict, masters: bool):
    """The scope rule of the default tolerance (docs/design_format.md): why a design without a written tolerance keeps
    the fixed one, or None (inexact steps)."""
    if masters:
        return "free_masters"
    if linear.get("krylov") == "fgmres":
        return "fgmres"
    if linear.get("preconditioner") == "secant":
        return "secant_preconditioner"
    if linear.get("lagging", 0) > 0:
        return "lagging"
    return None


def no_new_keys(res):
    """The options off: no record and no new key in any history entry (the bytes of today's results)."""
    nl = N.nonlinear(res)
    assert "linear" not in nl, sorted(nl)
    for e in nl["history"]:
        assert not set(NEW_ENTRY_KEYS) & set(e), e


def same_solution(a, b, points: dict) -> float:
    d = N.largest_difference(N.sample_3d(a, points), N.sample_3d(b, points))
    ma, mb = N.nonlinear(a)["history"][-1]["merit_after_J"], N.nonlinear(b)["history"][-1]["merit_after_J"]
    print(f"measured: field difference {d:.3e}, merit difference {abs(ma - mb) / abs(mb):.3e} (relative)")
    assert d < TOL_SAME_SOLUTION, d
    r = max(N.nonlinear(a)["history"][-1]["roundoff_J"], N.nonlinear(b)["history"][-1]["roundoff_J"])
    assert abs(ma - mb) <= TOL_MERIT * abs(mb) + 4 * r, (ma, mb, r)
    return d


def converged(res) -> dict:
    nl = N.nonlinear(res)
    assert nl["converged"] and "reason" not in nl, {k: nl.get(k) for k in ("converged", "reason", "history")}
    return nl


def no_linear_failure_warning(res):
    bad = [w for w in res.data["warnings"] if "3D linear solve did not converge" in w]
    assert not bad, bad


# ------------------------------------------------------------------------------------------------------ grammar
GOOD = [{}, {"tolerance": "fixed"}, {"tolerance": "eisenstat_walker"}, {"preconditioner": "tangent"},
        {"preconditioner": "secant"}, {"krylov": "pcg"}, {"krylov": "fgmres"}, {"lagging": 0}, {"lagging": 1},
        {"lagging": 2.5}, {"lagging": 100}, {"eta_max": 0.5}, {"eta_max": 1e-6},
        {"tolerance": "eisenstat_walker", "preconditioner": "secant", "krylov": "fgmres", "lagging": 3, "eta_max": 0.1}]


def test_linear_options_are_accepted(tmp_path):
    for i, lin in enumerate(GOOD):
        code, out = N.validate(sphere(lin), tmp_path, f"good{i}")
        assert code == 0 and out["ok"], (lin, out)


BAD = [
    ("notobject", "x", "/solver/static/linear", ()),
    ("list", [], "/solver/static/linear", ()),
    ("tolerance", {"tolerance": "loose"}, "/solver/static/linear/tolerance", ("fixed", "eisenstat_walker")),
    ("tolerance_num", {"tolerance": 1e-3}, "/solver/static/linear/tolerance", ("fixed", "eisenstat_walker")),
    ("preconditioner", {"preconditioner": "ams"}, "/solver/static/linear/preconditioner", ("tangent", "secant")),
    ("krylov", {"krylov": "gmres"}, "/solver/static/linear/krylov", ("pcg", "fgmres")),
    ("lagging_neg", {"lagging": -1}, "/solver/static/linear/lagging", ("lagging",)),
    ("lagging_small", {"lagging": 0.5}, "/solver/static/linear/lagging", ("lagging",)),
    ("lagging_big", {"lagging": 101}, "/solver/static/linear/lagging", ("lagging",)),
    ("lagging_str", {"lagging": "3"}, "/solver/static/linear/lagging", ("lagging",)),
    ("lagging_bool", {"lagging": True}, "/solver/static/linear/lagging", ("lagging",)),
    ("eta_max_zero", {"eta_max": 0}, "/solver/static/linear/eta_max", ("eta_max",)),
    ("eta_max_one", {"eta_max": 1}, "/solver/static/linear/eta_max", ("eta_max",)),
    ("eta_max_str", {"eta_max": "0.1"}, "/solver/static/linear/eta_max", ("eta_max",)),
]


@pytest.mark.parametrize("name,linear,where,words", BAD, ids=[b[0] for b in BAD])
def test_linear_options_refusals(tmp_path, name, linear, where, words):
    d = N.with_solver(N.case_3d("sphere_knee_1_coarse"), linear=linear)
    code, out = N.validate(d, tmp_path, name)
    assert code == 1 and out["where"] == where, out
    text = out["error"] + " " + out.get("hint", "")
    for w in words:
        assert w in text, (w, out)


def test_linear_options_unknown_fields(tmp_path):
    """Unknown keys inside `linear` list the five; `solver.static` lists `linear` (the exact edit of the Newton
    robustness tests' hint)."""
    code, out = N.validate(sphere({"forcing": "ew"}), tmp_path, "forcing")
    assert code == 1 and "unknown field 'forcing'" in out["error"], out
    assert out["hint"] == "Allowed fields here: eta_max, krylov, lagging, preconditioner, tolerance.", out
    code, out = N.validate(sphere(None, steps=[]), tmp_path, "steps")
    assert code == 1 and out["hint"] == ("Allowed fields here: continuation, gauge_refresh, initial_guess, linear, "
                                         "max_iterations, newton_rtol."), out


def test_linear_options_are_3d_only(tmp_path):
    """The axisymmetric engine factorizes its tangent directly: the options of an iterative solve are refused."""
    d = N.with_solver(N.axi_sphere("knee", 1.0), linear={"tolerance": "eisenstat_walker"})
    code, out = N.validate(d, tmp_path)
    assert code == 1 and out["where"] == "/solver/static/linear" and "3D" in out["error"], out


def test_fault_hook_knows_the_new_faults(solve, tmp_path, monkeypatch):
    """`ascent:<k>` and `lagged_solve:<k>` (k >= 0) are faults of the hook; malformed ones are refused before meshing.
    A fault that never applies (iteration 99) changes nothing."""
    for bad in ("ascent", "ascent:", "ascent:-1", "ascent:x", "lagged_solve:-2", "lagged_solve", "inexact_cap:0",
                "inexact_cap"):
        monkeypatch.setenv(N.FAULT, bad)
        with pytest.raises(axmp.AxionMultiPhysicsError, match=N.FAULT):
            axmp.Design(sphere()).solve(workdir=str(tmp_path / "f"), verbose=0)
        assert not list((tmp_path / "f").glob("*.msh")), bad
    monkeypatch.delenv(N.FAULT)
    base = solve(sphere())
    for good in ("ascent:99", "lagged_solve:99"):
        res = solve(sphere(), env={N.FAULT: good})
        assert N.sample_3d(res, SPHERE_POINTS) == N.sample_3d(base, SPHERE_POINTS), good


# ------------------------------------------------------------------------------------------------------ the options off
def test_written_out_defaults_equal_the_default(solve):
    """`linear` with every default written out (inexact steps, eta_max 1e-2, AMS on the tangent, PCG, no lagging)
    solves exactly as the design without the key (the same iterates, the same linear solves, bit for bit); the records
    differ only in `tolerance_source`. A design outside the scope rule (the ring: a free master) without the key solves
    exactly as with `"tolerance": "fixed"` and has no record (today's bytes, which the harness checks against main)."""
    base = solve(sphere())
    written = solve(sphere({"tolerance": "eisenstat_walker", "eta_max": 1e-2, "preconditioner": "tangent",
                            "krylov": "pcg", "lagging": 0}))
    nl = check_linear_record(written, EW)
    nb = check_linear_record(base, {})
    assert N.sample_3d(written, SPHERE_POINTS) == N.sample_3d(base, SPHERE_POINTS)
    assert nl["history"] == nb["history"], (nl["history"], nb["history"])
    strip = lambda s: {k: v for k, v in s.items() if not k.endswith("_s")}  # noqa: E731
    assert [strip(s) for s in written.data["solver"]["solves"]] == [strip(s) for s in base.data["solver"]["solves"]]
    timing = ("_seconds", "seconds")
    tidy = lambda r: {k: v for k, v in r.items() if not k.endswith(timing) and k not in ("tolerance_source", "guess")}  # noqa: E731
    assert tidy(nl["linear"]) == tidy(nb["linear"]), (nl["linear"], nb["linear"])
    outside = solve(ring())
    no_new_keys(outside)
    fixed = solve(ring(FIXED))
    nf = check_linear_record(fixed, FIXED)
    assert N.sample_3d(outside, RING_POINTS) == N.sample_3d(fixed, RING_POINTS)
    for e, f in zip(nf["history"], N.nonlinear(outside)["history"]):
        assert {k: v for k, v in e.items() if k not in NEW_ENTRY_KEYS} == f, (e, f)


def test_the_default_tolerance_follows_the_scope_rule(solve):
    """Without a written tolerance the steps are inexact for PCG with AMS on the tangent, laws with an energy and no
    free master or circuit; otherwise the fixed tolerance, and the record says why (fixed_because). The written
    tolerance always wins."""
    for lin, why in (({"krylov": "fgmres"}, "fgmres"), ({"preconditioner": "secant"}, "secant_preconditioner"),
                     ({"lagging": 3}, "lagging")):
        rec = N.nonlinear(solve(sphere(lin)))["linear"]
        assert rec["tolerance"] == "fixed" and rec["fixed_because"] == why, (lin, rec)
    rec = N.nonlinear(solve(sphere({"krylov": "fgmres", "tolerance": "eisenstat_walker"})))["linear"]
    assert rec["tolerance"] == "eisenstat_walker" and rec["tolerance_source"] == "given", rec
    rec = N.nonlinear(solve(ring({})))["linear"]
    assert rec["tolerance"] == "fixed" and rec["fixed_because"] == "free_masters", rec
    nl = N.nonlinear(solve(sphere()))
    assert nl["linear"]["tolerance"] == "eisenstat_walker" and nl["linear"]["tolerance_source"] == "default", nl


# ------------------------------------------------------------------------------------------------------ inexact Newton
def test_inexact_newton_reaches_the_same_solution(solve):
    """Eisenstat-Walker forcing (4.4): the forcing terms follow the stated rule, the first step is solved loosely (the
    per-call tolerance reaches the Krylov solver), PCG from zero gives descent at every step without a retry,
    convergence is carried by the residual test alone (4.3), loose solves raise no linear-solve warning, the solution
    is today's, and the step solves cost fewer Krylov iterations in total."""
    base = solve(sphere(FIXED))
    res = solve(sphere(EW))
    nl = converged(res)
    check_linear_record(res, EW)
    tight = res.data["solver"]["options"]["tol"]
    replay_forcing(nl, tight)
    h = nl["history"]
    assert h[0]["forcing_term"] == ETA0 and h[0]["linear_relative_residual"] > LOOSE, h[0]
    for e in h:
        assert e["slope_J"] < 0 and e["descent_retries"] == 0, e
    assert nl["relative_residual"] < RES_TOL, nl["relative_residual"]
    no_linear_failure_warning(res)
    same_solution(res, base, SPHERE_POINTS)
    nb = N.nonlinear(base)
    base_steps = sum(s["iterations"] for s in base.data["solver"]["solves"][1:1 + nb["newton_iterations"]])
    assert sum(e["krylov_iterations"] for e in h) <= base_steps, ([e["krylov_iterations"] for e in h], base_steps)


def test_lift_solves_stay_tight_under_inexact_newton(solve):
    """A free master's lift solves enter the Schur complement of the masters (4.4): under inexact Newton they stay at
    the fixed tolerance, while the step solves are loose. The prescribed net current is met and the solution is the
    one of the fixed-tolerance solve. (The plant "lift solves loosened" makes the first entry's lift tolerance the
    forcing term, 1e-2.)"""
    fixed = solve(ring({}))
    nf = converged(fixed)
    check_linear_record(fixed, {})
    assert all(len(e["lift_solves"]) == 1 for e in nf["history"]), nf["history"]
    res = solve(ring(EW))
    nl = converged(res)
    check_linear_record(res, EW)
    tight = res.data["solver"]["options"]["tol"]
    replay_forcing(nl, tight)
    assert nl["history"][0]["forcing_term"] == ETA0 > 1e3 * tight, nl["history"][0]   # premise: loosening would show
    for e in nl["history"]:
        assert len(e["lift_solves"]) == 1, e
        for ls in e["lift_solves"]:
            assert ls["tolerance"] == tight and ls["relative_residual"] < TOL_LIFT_RESIDUAL, (e["iter"], ls)
    print("measured: lift residuals", max(ls["relative_residual"] for e in nl["history"] for ls in e["lift_solves"]))
    for r in (fixed, res):
        g = r.data["static"]["bodies"]
        currents = [x["net_current_A"] for b in g for x in b["generators"]]
        print("measured: net current error", abs(currents[0] - RING_TARGET_A) / RING_TARGET_A)
        assert len(currents) == 1 and currents[0] == pytest.approx(RING_TARGET_A, rel=TOL_NET_CURRENT), currents
    same_solution(res, fixed, RING_POINTS)
    no_linear_failure_warning(res)


# ------------------------------------------------------------------------------------------------------ descent check
@pytest.mark.parametrize("krylov", ["fgmres", pytest.param("pcg", marks=slow)])
def test_a_direction_that_is_not_descent_is_solved_again_tighter(solve, krylov):
    """FGMRES does not guarantee a descent direction (4.4): the slope g.d of every inexact direction is checked before
    the line search and the solve repeated at a hundredth of its tolerance otherwise. The hook `ascent:1` negates the
    first direction of Newton iteration 1 (a stand-in for a non-descent Krylov result); the solve converges to the
    same solution through one tightened solve. (Plant: the check missing; the line search then refuses the uphill
    direction and the stage ends line_search_collapsed.)"""
    lin = dict(EW, krylov=krylov)
    clean = solve(sphere(lin))
    nc = converged(clean)
    assert len(nc["history"]) >= 2, nc["history"]     # premise: iteration 1 exists
    res = solve(sphere(lin), env={N.FAULT: "ascent:1"})
    nl = converged(res)
    check_linear_record(res, lin)
    e = nl["history"][1]
    assert e["descent_retries"] >= 1 and e["slope_J"] < 0, e
    assert e["linear_tolerance"] <= 1e-2 * e["forcing_term"] * (1 + 1e-12), e
    same_solution(res, clean, SPHERE_POINTS)
    same_solution(clean, solve(sphere(FIXED)), SPHERE_POINTS)


def test_a_direction_that_stays_uphill_ends_the_stage(solve):
    """At the fixed tolerance there is nothing to tighten: an uphill direction is handed to the line search, which
    refuses it; the stage ends line_search_collapsed at iteration 1 with no retry, the directional check passes (the
    merit is consistent; the direction was not descent) and the results are marked not converged."""
    lin = {"krylov": "fgmres"}
    res = solve(sphere(lin), env={N.FAULT: "ascent:1"})
    nl = N.nonlinear(res)
    check_linear_record(res, lin)
    assert not nl["converged"] and nl["reason"] == "line_search_collapsed" and nl["newton_iterations"] == 2, nl
    e = nl["history"][1]
    assert e["descent_retries"] == 0 and e["step"] == 0.0 and e["slope_J"] > 0, e
    assert nl["directional_derivative_check"]["passed"] is True, nl["directional_derivative_check"]
    N.assert_marked_not_converged(res.data, "line_search_collapsed")


# ------------------------------------------------------------------------------------------------------ lagging
def test_lagging_keeps_the_hierarchy_and_reaches_the_same_solution(solve):
    """AMS lagging (4.4): the hierarchy is rebuilt exactly when the stated rule says so (replayed from the recorded
    counts), the rule is exercised on this design (premise: a step tries the kept hierarchy; measured: the second
    step's try fails, at both tolerances, while the saturated set moves, and the stage then builds a hierarchy for
    every step, which the replay checks), the tangent is assembled once per step (handed to the solve cache), and the
    solution is today's."""
    base = solve(gradient_shell(FIXED))
    lin = {"lagging": 3}
    res = solve(gradient_shell(lin))
    nl = converged(res)
    check_linear_record(res, lin)
    replay_lagging(nl, 3)
    rec = nl["linear"]
    assert any(e["preconditioner"] != "built" for e in nl["history"]), nl["history"]   # premise: a reuse was tried
    assert rec["operator_assemblies"] == rec["newton_steps"], rec
    same_solution(res, base, SHELL_POINTS)
    both = dict(EW, lagging=3)
    res2 = solve(gradient_shell(both))
    nl2 = converged(res2)
    check_linear_record(res2, both)
    replay_lagging(nl2, 3)
    replay_forcing(nl2, res2.data["solver"]["options"]["tol"])
    rec2 = nl2["linear"]
    assert any(e["preconditioner"] != "built" for e in nl2["history"]), nl2["history"]  # premise: a reuse was tried
    assert rec2["operator_assemblies"] == rec2["newton_steps"], rec2
    same_solution(res2, base, SHELL_POINTS)


def test_a_failed_solve_on_a_kept_hierarchy_is_repeated_on_a_new_one(solve):
    """A Newton-step solve that fails on a reused hierarchy is repeated once on a hierarchy built for the current
    operator before the stage gives up (section 4), and the stage then builds a hierarchy for every step. The hook
    `lagged_solve:<k>` fails the solve of iteration k when its hierarchy was reused, k the first iteration that tries
    a kept hierarchy in the clean run (measured on this design: that try fails by itself at the fixed tolerance, while
    the saturated set moves; the hook makes the path deterministic wherever a try would succeed). A solve on a kept
    hierarchy stops at the lagging rule's budget, so a failure there costs at most about `lagging` times the iterations
    of the step that built the hierarchy, plus the repeat."""
    lin = {"lagging": 3}
    clean = solve(gradient_shell(lin))
    hc = N.nonlinear(clean)["history"]
    k = next((i for i, e in enumerate(hc) if e["preconditioner"] != "built"), None)
    assert k is not None, hc                                                     # premise: a step tries a hierarchy
    ref = None
    for e in hc:   # each failure on a kept hierarchy is bounded by its budget plus a repeat
        if e["preconditioner"] == "rebuilt_after_failure":
            assert e["krylov_iterations"] <= 5 * ref, (e, ref)
        if e["preconditioner"] != "reused":
            ref = max(1, e["krylov_iterations"])
    res = solve(gradient_shell(lin), env={N.FAULT: f"lagged_solve:{k}"})
    nl = converged(res)
    check_linear_record(res, lin)
    assert nl["history"][k]["preconditioner"] == "rebuilt_after_failure", nl["history"][k]
    assert all(e["preconditioner"] == "built" for e in nl["history"][k + 1:]), nl["history"]
    expected = N.nonlinear(clean)["linear"]["lagged_failures"] + (hc[k]["preconditioner"] == "reused")
    assert nl["linear"]["lagged_failures"] == expected >= 1, (nl["linear"], expected)
    replay_lagging(nl, 3)
    same_solution(res, clean, SHELL_POINTS)
    same_solution(clean, solve(gradient_shell(FIXED)), SHELL_POINTS)


# ------------------------------------------------------------------------------------------------------ secant
@pytest.mark.parametrize("krylov", ["pcg", pytest.param("fgmres", marks=slow)])
def test_secant_preconditioner_reaches_the_same_solution(solve, krylov):
    """AMS on the isotropic secant operator as the preconditioner of the tangent (4.4): the same solution; the secant
    operator is assembled for every hierarchy; and the Krylov counts differ from AMS on the tangent in at least one
    step, since the two operators differ where the iron saturates (premise from the saturation statistics)."""
    base = solve(sphere(FIXED))
    nb = converged(base)
    reg = next(iter(nb["regions"].values())) if isinstance(nb["regions"], dict) else nb["regions"][0]
    assert reg["mu_r_differential_min"] < 0.5 * reg["mu_r_secant_min"], reg   # premise: an anisotropic tangent
    lin = {"preconditioner": "secant", "krylov": krylov}
    res = solve(sphere(lin))
    nl = converged(res)
    check_linear_record(res, lin)
    assert nl["linear"]["ams_setups"] == nl["linear"]["newton_steps"], nl["linear"]
    if krylov == "pcg":
        assert [e["krylov_iterations"] for e in nl["history"]] != [e["krylov_iterations"] for e in nb["history"]]
    same_solution(res, base, SPHERE_POINTS)


# ------------------------------------------------------------------------------------------------------ stages
def test_forcing_and_lagging_restart_with_each_stage(solve):
    """Each Newton stage (here the explicit schedule [0.5, 1]) starts its forcing sequence at eta0 and builds its own
    hierarchy; the record's totals cover both stages."""
    lin = dict(EW, lagging=3)
    sched = {"scale": "sources", "factors": [0.5, 1.0]}
    res = solve(sphere(lin, continuation=sched))
    nl = converged(res)
    check_linear_record(res, lin, single_stage=False)
    c = nl["continuation"]
    assert [s["factor"] for s in c["steps"]] == [0.5, 1.0] and all(s["converged"] for s in c["steps"]), c
    assert nl["linear"]["newton_steps"] == c["newton_iterations"] == nl["total_newton_iterations"], (nl["linear"], c)
    replay_forcing(nl, res.data["solver"]["options"]["tol"])     # the last stage's history, from its own start
    replay_lagging(nl, 3)
    assert nl["history"][0]["preconditioner"] == "built", nl["history"][0]
    assert nl["linear"]["ams_setups"] >= 2, nl["linear"]        # one hierarchy per stage at least


# ------------------------------------------------------------------------------------------------------ MPI
@mpi
@slow
def test_decisions_are_identical_on_every_rank(solve, monkeypatch):
    """Lagging and the forcing term on three ranks (4.6): every rank takes the same decisions (a rank that built a
    hierarchy alone would wait forever in its collective setup: the launcher's time limit turns that into a failure),
    the record replays, and the solution is the one-rank solution."""
    monkeypatch.setenv("AXMP_MPI_TIMEOUT", "900")
    lin = dict(EW, lagging=3)
    one = solve(gradient_shell(lin))
    res = solve(gradient_shell(lin), ranks=3)
    nl = converged(res)
    assert res.data["mesh"]["mpi_ranks"] == 3, res.data["mesh"]
    check_linear_record(res, lin)
    replay_lagging(nl, 3)
    replay_forcing(nl, res.data["solver"]["options"]["tol"])
    same_solution(res, one, SHELL_POINTS)


# ------------------------------------------------------------------------------------------------------ hierarchy, body, bound
def test_a_kept_hierarchy_serves_the_lift_solves(solve):
    """A kept hierarchy serves every solve of its step: the step solve and the free master's lift solve (the ring with
    a prescribed net current, lagging 100: the rule keeps the first hierarchy unless a solve fails). The record's
    setups are exactly the steps that built one, and the solution is the one rebuilt at every step."""
    lin = {"tolerance": "fixed", "lagging": 100}
    res = solve(ring(lin))
    nl = converged(res)
    check_linear_record(res, lin)   # ams_setups == the entries not "reused"
    assert any(e["preconditioner"] == "reused" for e in nl["history"]), nl["history"]   # premise: a reuse
    replay_lagging(nl, 100)
    same_solution(res, solve(ring({})), RING_POINTS)


def test_inexact_newton_with_a_superconducting_body_next_to_saturated_iron(solve):
    """A superconducting ring with a prescribed net current (a free master) touching an iron core that a winding
    saturates (the G0 design): with inexact steps every direction is descent without a retry and the stage converges
    without falling back to fixed-tolerance steps, at the fixed-tolerance solution. The step's gradient part is removed
    from its free entries only (the exact adjoint of the right-hand side's cleaning): with the lift's essential entries
    in the mass product, the slope near convergence was +6.4e-9 J against the model's -6.7e-9 J at every tolerance, and
    the inexact stage collapsed."""
    d = N.g0_design("iron3d_order1")
    d.pop("pickup", None)
    fixed = solve(with_linear(d, {"tolerance": "fixed"}))
    converged(fixed)
    res = solve(with_linear(d, EW))
    nl = converged(res)
    check_linear_record(res, EW)
    assert nl["history"][0]["lift_solves"], nl["history"][0]   # premise: a free master
    assert not nl["linear"]["fallback"]["solve"] and "fallback_to_fixed" not in nl, nl["linear"]["fallback"]
    for e in nl["history"]:
        assert e["slope_J"] < 0 and e["descent_retries"] == 0, e
    same_solution(res, fixed, IRON3D_POINTS)


def test_an_inexact_stage_that_does_not_converge_is_run_again_with_fixed_steps(solve):
    """The fallback: one stage at the full drive (continuation off) capped at the number of steps the exact iteration
    needs; with the forcing term capped at 0.9 the inexact run does not converge within them, so the drive's stages
    run again from the initial guess with fixed-tolerance steps, converge, and are the fixed-tolerance run bit for bit.
    The record says so (fallback_to_fixed: the discarded steps, the stages and why)."""
    one = {"continuation": N.no_continuation()}
    fixed = solve(sphere({"tolerance": "fixed"}, **one))
    n = converged(fixed)["newton_iterations"]
    lin = dict(EW, eta_max=0.9)
    res = solve(sphere(lin, max_iterations=n, **one))
    nl = converged(res)
    check_linear_record(res, lin)
    assert nl["linear"]["fallback"] == {"solve": True, "stages": 0, "discarded_steps": n}, nl["linear"]["fallback"]
    fb = nl["fallback_to_fixed"]
    assert {k: v for k, v in fb.items() if k != "warnings"} == \
        {"after_iterations": n, "stages": 1, "reason": "iteration_cap"}, fb
    assert fb["warnings"] == [], fb   # the capped inexact run's solves all met their own tolerances
    assert "continuation" not in nl or len(nl["continuation"]["steps"]) == 1, nl["continuation"]
    assert N.sample_3d(res, SPHERE_POINTS) == N.sample_3d(fixed, SPHERE_POINTS)
    nf = N.nonlinear(fixed)
    assert [e["merit_J"] for e in nl["history"]] == [e["merit_J"] for e in nf["history"]], (nl["history"], nf["history"])


def test_a_discarded_inexact_run_leaves_nothing_in_the_result(solve):
    """After the fallback the result is the exact run's alone: the inexact run's step solves, made to fail by the test
    hook (inexact_cap:1, a real failed solve with its warning and residual), leave neither a warning nor a residual in
    the result; their warnings move into fallback_to_fixed, and the guess's counters are the exact run's. The fields
    are the fixed-tolerance run's bit for bit."""
    fixed = solve(sphere(FIXED))
    res = solve(sphere(EW), env={N.FAULT: "inexact_cap:1"})
    nl = converged(res)
    fb = nl["fallback_to_fixed"]
    assert fb["reason"] == "linear_solve_failed", fb
    assert any("3D linear solve did not converge" in w for w in fb["warnings"]), fb   # premise: a real failure
    no_linear_failure_warning(res)
    assert res.data["solver"]["max_relative_residual"] == fixed.data["solver"]["max_relative_residual"], \
        (res.data["solver"]["max_relative_residual"], fixed.data["solver"]["max_relative_residual"])
    assert nl["linear"]["guess"]["krylov_iterations"] == N.nonlinear(fixed)["linear"]["guess"]["krylov_iterations"]
    assert N.sample_3d(res, SPHERE_POINTS) == N.sample_3d(fixed, SPHERE_POINTS)


def test_a_capped_inexact_stage_is_extended_with_inexact_steps(solve):
    """A capped first stage that is still progressing is extended from its own iterate with inexact steps, before any
    fallback: the sphere capped one step short of what inexact Newton needs converges in its extension with no step
    solved at the fixed tolerance (a fallback per stage would have run the capped stage again exactly: measured on
    the sharp knee at mu_r 5e4, 171 s against 40 s)."""
    n = converged(solve(sphere(EW)))["newton_iterations"]
    assert n >= 3, n   # premise: a cap below it leaves steps
    res = solve(sphere(EW, max_iterations=n - 1))
    nl = converged(res)
    st = nl["continuation"]["steps"]
    assert [(s["factor"], s.get("extension", False), s["reason"]) for s in st] == \
        [(1.0, False, "iteration_cap"), (1.0, True, "converged")], st
    assert "fallback_to_fixed" not in nl, nl["fallback_to_fixed"]
    assert nl["linear"]["fallback"] == {"solve": False, "stages": 0, "discarded_steps": 0}, nl["linear"]["fallback"]
    tight = res.data["solver"]["options"]["tol"]
    assert all(e["forcing_term"] > tight for e in nl["history"]), nl["history"]   # the extension's steps: inexact


def test_the_true_linear_residual_of_an_inexact_step_is_bounded(solve):
    """The forcing term bounds the Krylov method's preconditioned residual, the true relative residual |K d + F| / |F|
    of a step can be several times larger: a step whose true residual is above 0.3 is solved again tenfold tighter.
    With the forcing term capped at 0.9 on the table-law shell every direction meets the bound (check_linear_record),
    the forcing terms follow the rule with the recorded cap, and the solve reaches the same solution."""
    lin = dict(EW, eta_max=0.9)
    res = solve(gradient_shell(lin))
    nl = converged(res)
    check_linear_record(res, lin, single_stage=not nl["linear"]["fallback"]["solve"])
    if not nl["linear"]["fallback"]["solve"]:
        replay_forcing(nl, res.data["solver"]["options"]["tol"])
    print("bound:", nl["linear"]["residual_retries"], [e["linear_relative_residual"] for e in nl["history"]])
    assert nl["linear"]["residual_retries"] >= 1, nl["linear"]   # premise (measured: 1): a step solved again
    same_solution(res, solve(gradient_shell(FIXED)), SHELL_POINTS)


def test_the_last_step_field_change_is_recorded(solve):
    """static.nonlinear.last_step_field_change: the last accepted step's largest relative change of B in the law's
    elements, which after a superlinear iteration bounds the distance of the iterate before it to the solution. For the
    sphere with exact and with inexact steps it is recorded, small, and the two converged solutions differ at the
    sample points by less than the sum of the two."""
    a, b = solve(sphere(FIXED)), solve(sphere(EW))
    ca, cb = N.nonlinear(a)["last_step_field_change"], N.nonlinear(b)["last_step_field_change"]
    assert positive(ca) and positive(cb) and ca < 1e-3 and cb < 1e-3, (ca, cb)
    d = N.largest_difference(N.sample_3d(a, SPHERE_POINTS), N.sample_3d(b, SPHERE_POINTS))
    print("last step field change:", ca, cb, "difference", d)
    assert d <= ca + cb, (d, ca, cb)


# ------------------------------------------------------------------------------------------------------ docs and study
def test_documentation_names_the_options():
    fmt = (ROOT / "docs" / "design_format.md").read_text()
    for w in ("solver.static.linear", "eisenstat_walker", "secant", "fgmres", "lagging"):
        assert w in fmt, w
    dev = (ROOT / "docs" / "developer" / "testing.md").read_text()
    assert "ascent:" in dev and "lagged_solve:" in dev
    assert "solver.static.linear" in (ROOT / "llms.txt").read_text()
    ch = (ROOT / "CHANGELOG.md").read_text()
    # the notes since 0.2.0: "Unreleased" (or, once released, "0.3.0 (date)") down to the 0.2.0 section
    m = re.search(r"^## (?:Unreleased|0\.3\.0\b[^\n]*)\n(.*?)(?=^## 0\.2\.0)", ch, re.S | re.M)
    assert m, "CHANGELOG: no section for the notes since 0.2.0"
    notes = m.group(1)
    assert "Eisenstat" in notes and "lagging" in notes, "CHANGELOG notes since 0.2.0"


def test_study_record_covers_the_protocol():
    """The study of 10.2 ("iteration and time tables for the three preconditioner options; total cost against a
    linear solve"), measured and recorded (benchmarks/newton_cost_3d.py): every cell of the plan is in the record;
    every cell that is not a secant-preconditioned one converged (the capped case's cells end at their cap of 10
    Newton steps, or converge; a tight cell may stop at the merit's round-off floor below 1e-12); every converged cell
    reached the reference's solution and the tight one's; the cost of each converged cell is given in linear
    solves."""
    rec = json.loads(study.REC.read_text())
    assert rec["format"] == study.FORMAT
    cells = rec["cells"]
    missing = [c for c in study.plan() if c not in cells]
    assert not missing, missing
    for c in study.plan():
        s = cells[c]
        case, k, _ = study.split(c)
        secant = k in ("secant_pcg", "secant_fgmres")
        if case.endswith("_capped") and "error" not in s and not s.get("converged", False) and not secant:
            assert s["reason"] == "iteration_cap" and len(s["history"]) == study.CAPPED["max_iterations"], (c, s)
            continue
        if k == "tight":   # the accuracy reference: converged to 1e-13, or at the merit's round-off floor
            assert study.tight_reference(s), (c, s.get("reason"), s.get("relative_residual"))
            continue
        if k == "tight":   # the accuracy reference: converged to 1e-13, or at the merit's round-off floor
            assert study.tight_reference(s), (c, s.get("reason"), s.get("relative_residual"))
            continue
        if "error" in s or not s.get("converged", False):
            assert k in ("secant_pcg", "secant_fgmres"), (c, s.get("error"), s.get("reason"))
            continue
        assert s["cost_in_linear_solves"] > 0, c
        if k not in ("base", "linear_twin"):
            assert s["field_difference_vs_base"] < TOL_SAME_SOLUTION, (c, s["field_difference_vs_base"])
        if "field_difference_vs_tight" in s:   # every converged run within the ceiling of the tight solution
            assert s["field_difference_vs_tight"] < TOL_SAME_SOLUTION, (c, s["field_difference_vs_tight"])
        if "field_difference_vs_tight" in s:   # every converged run within the ceiling of the tight solution
            assert s["field_difference_vs_tight"] < TOL_SAME_SOLUTION, (c, s["field_difference_vs_tight"])
    same = cells[f"shell_smooth_50000_knee/tangent_pcg/np{study.RANKS_MAIN}"]
    ref = cells[f"shell_smooth_50000_knee/base/np{study.RANKS_MAIN}"]
    assert same["krylov_steps"] == ref["krylov_steps"] and same["samples"] == ref["samples"], (same, ref)


def test_study_table_matches_the_record():
    """The page's tables are generated from the record, never edited by hand."""
    rec = json.loads(study.REC.read_text())
    page = study.doc_section(study.DOC.read_text())
    assert page is not None, "docs/validation/ams_robustness.md has no study section"
    assert page == study.markdown(rec)


def test_forcing_table_matches_the_record():
    """The largest forcing term (benchmarks/newton_forcing_3d.py): the page's table is the record's, and the default
    1e-2 converges on every case of the sweep, where Eisenstat and Walker's 0.9 does not converge at the sharp knee."""
    import newton_forcing_3d as forcing
    rec = json.loads(forcing.REC.read_text())
    page = forcing.doc_section(forcing.DOC.read_text())
    assert page is not None and page == forcing.markdown(rec)
    for c in forcing.CASES:
        assert rec["runs"][f"{c}/eta0.01"].get("converged"), (c, rec["runs"][f"{c}/eta0.01"])
    assert not rec["runs"]["shell_knee_50000_knee_o1/eta0.9"].get("converged"), rec["runs"]
