"""The 3D static solve with a background field and nonlinear iron (the law evaluated at the total field).

Formulation (docs/design note of the nonlinear-magnetics line, section 1): the reaction potential u solves
int F . curl v + eps u . v = int J . v with F = H(B_bg + curl u) - nu_vac B_bg in magnetic elements and nu_vac curl u
in vacuum; Newton with an Armijo line search on the merit
Pi = int [w(B_tot) - w(B_bg) - nu_vac B_bg . curl u] + eps/2 |u|^2 - b . u. Every consumer of the static state (the
pickup's secant operator, the surface-loss permeability, the energy modes, the iteration-0 diagnostics) reads B_tot.

References, all independent of the engines (none calls or copies engine code):
* closed forms (benchmarks/nonlinear_magnetic_reference.py): a uniformly magnetized sphere and a spheroid in a uniform
  field (N = 1/3; the oblique spheroid's two coupled equations), and the reaction secant form of the sphere;
* the independent scalar-potential solver of a saturating spherical shell (benchmarks/nonlinear_shell_solver.py);
* the existing total-field path: the same iron driven by a winding, against the winding's vacuum field given as a
  grid background (tests/_coil_field.py), on an identical mesh;
* the linear-material path: a knee law far below its knee against the linear material.

The designs are in tests/data/background_nonlinear_3d/cases.json (make_cases.py writes it). Order 1 elements on
coarse meshes, with a refinement pair where a rate is asserted. Tolerances are ten times the values measured on the
reference platform, under the ceilings stated next to them, unless the comment says otherwise.
"""
from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import axionmultiphysics as axmp

pytestmark = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "tests"))
import _coil_field  # noqa: E402
import nonlinear_magnetic_reference as nmr  # noqa: E402

CASES = json.loads((ROOT / "tests" / "data" / "background_nonlinear_3d" / "cases.json").read_text())["cases"]
SLOW = bool(os.environ.get("AXMP_SLOW"))
MPI = bool(os.environ.get("AXMP_MPI"))
slow = pytest.mark.skipif(not SLOW, reason="several 3D solves; set AXMP_SLOW=1")
MU0 = 4e-7 * math.pi
MU0_ENGINE = 1.25663706212e-6  # the engine's mu0 (CODATA 2018, cpp/include/axionmultiphysics/units.hpp): identities
NU0 = 1.0 / MU0
GAUGE_FREE = {"AXMP_GAUGE": "0", "AXMP_AMS_SINGULAR": "1"}  # eps = 0 with AMS's singular mode
INTERIOR = [(0, 0, 0), (0.03, 0, 0), (-0.03, 0, 0), (0, 0.03, 0), (0, -0.03, 0), (0, 0, 0.03), (0, 0, -0.03)]


# ------------------------------------------------------------------------------------------------------ helpers
def design(cid: str) -> dict:
    case = CASES[cid]
    d = copy.deepcopy(case["design"])
    p = case["params"]
    if "coil" in p and "grid" in p:
        d["background"] = _coil_field.coil_grid(p["coil"], p["grid"])
    return d


@contextlib.contextmanager
def environ(env: dict):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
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
    root = tmp_path_factory.mktemp("bg_nonlinear_3d")

    def run(cid: str, env: dict | None = None, ranks: int = 1, d: dict | None = None):
        env = env or {}
        key = (cid, tuple(sorted(env.items())), ranks, json.dumps(d, sort_keys=True) if d else "")
        if key not in _SOLVED:
            tag = f"{cid}_{len(_SOLVED)}"
            with environ(env):
                _SOLVED[key] = axmp.Design(d or design(cid)).solve(root / tag, verbose=0, mpi_ranks=ranks)
        return _SOLVED[key]

    return run


def mean_B(res, pts) -> np.ndarray:
    s = res.sample([p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts])
    return np.array([np.mean(s["Bx"]), np.mean(s["By"]), np.mean(s["Bz"])])


def B_at(res, pts) -> np.ndarray:
    s = res.sample([p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts])
    return np.array([s["Bx"], s["By"], s["Bz"]]).T


def law(cid: str):
    return nmr.law_from_material(CASES[cid]["design"]["materials"]["fe"])


def check_newton(res, residual_bound: float = 1e-9) -> dict:
    """The Newton record of a solve with a background and iron: converged by the residual test, a history entry per
    iteration, every accepted step an Armijo step (or a step whose merit change is below the recorded round-off and
    whose residual fell), the merit never rising, and each iteration starting at the merit the previous one accepted.
    """
    nl = res.data["static"]["nonlinear"]
    assert nl["converged"], nl
    assert nl["relative_residual"] < residual_bound, nl
    assert nl["line_search"] == "armijo", nl
    h = nl["history"]
    assert len(h) == nl["newton_iterations"], nl
    keys = {"iter", "relative_residual", "merit_J", "slope_J", "step", "halvings", "accepted_by", "merit_after_J",
            "roundoff_J", "update"}
    for k, e in enumerate(h):
        assert keys <= set(e), e
        assert e["iter"] == k
        assert e["slope_J"] < 0, e
        assert e["step"] == 2.0 ** -e["halvings"], e
        if e["accepted_by"] == "merit":
            assert e["merit_after_J"] <= e["merit_J"] + 1e-4 * e["step"] * e["slope_J"], e
        else:
            assert e["accepted_by"] == "residual", e
            assert abs(e["merit_after_J"] - e["merit_J"]) <= e["roundoff_J"], e
        if k > 0:
            assert e["merit_J"] == pytest.approx(h[k - 1]["merit_after_J"], rel=1e-13, abs=1e-300), (k, e, h[k - 1])
    return nl


# ------------------------------------------------------------------------------------- 1. linear limit, uniform
# Psi is not compared: an azimuthal pickup ring coaxial with an axial field couples to it only through the mesh's
# breaking of the rotational symmetry (Psi of order 1e-12 of its natural scale; tests/test_3d.py,
# test_gauge_regularization_does_not_change_the_results). Fields and forces are compared on the identical meshes of
# the two designs, so their pointwise discretization noise is common to both.
QUANTITIES_LIMIT = ("B_samples", "L_p_H", "L_p_from_flux_H", "Gamma_pickup_ring", "Gamma_cu_ring", "F_winding",
                    "F_ring", "F_core", "energy")
LIMIT_POINTS = [(0, 0, 0), (0.03, 0, 0.05), (0, 0.04, -0.05), (0.075, 0, 0), (0.12, 0, 0), (0, 0, 0.15)]


def limit_quantities(res, knee: bool) -> dict:
    D = res.data
    st, pk = D["static"], D["pickup"]
    loss = pk["losses"]["surfaces"]
    f = st["forces"]
    return {"B_samples": B_at(res, LIMIT_POINTS).ravel(), "L_p_H": pk["L_p_H"], "L_p_from_flux_H": pk["L_p_from_flux_H"],
            "Gamma_pickup_ring": loss["pickup_ring"]["Gamma"],
            "Gamma_cu_ring": loss["cu_ring"]["Gamma"], "F_winding": np.array(f["windings"]["w"]["F_N"]),
            "F_ring": np.array(f["superconductors"][next(iter(f["superconductors"]))]["F_N"]),
            "F_core": np.array(f["magnetic_materials"]["core"]["F_N"]),
            # in the linear limit the reaction secant form is the linear design's energy_J (section 6.1)
            "energy": st["reaction_secant_form_J"] if knee else st["energy_J"]}


def rel_diff(a, b) -> float:
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def test_linear_limit_uniform_background(solve):
    """A knee law far below its knee (B_sat 1000 T) is the linear material of the same mu_r. The two paths differ
    only in the gauge mass (nu_vac-scaled in iron elements, nu_e-scaled in a linear material), whose effect is linear
    in kappa: at kappa = 1e-12 (the default) and 1e-11 the differences d(kappa) of fields, forces, L_p (two ways),
    Gamma and energy extrapolate to d(0) at the solver tolerance, and d(1e-12) itself is the gauge bias. (The
    gauge-free mode, AXMP_GAUGE=0 with AMS's singular mode, breaks down in PCG on this design with its closed
    superconducting ring: measured.)"""
    k1, k2 = 1e-12, 1e-11
    q = {}
    for k in (k1, k2):
        env = {"AXMP_GAUGE": f"{k:g}"}
        check_newton(solve("limit_uniform_knee", env))
        q[k] = {law_: limit_quantities(solve(f"limit_uniform_{law_}", env), law_ == "knee") for law_ in ("knee", "linear")}
    out = {}
    for name in QUANTITIES_LIMIT:
        scale = max(float(np.max(np.abs(np.atleast_1d(q[k1]["linear"][name])))), 1e-300)
        d1 = np.atleast_1d(np.asarray(q[k1]["knee"][name], float) - np.asarray(q[k1]["linear"][name], float))
        d2 = np.atleast_1d(np.asarray(q[k2]["knee"][name], float) - np.asarray(q[k2]["linear"][name], float))
        d0 = (k2 * d1 - k1 * d2) / (k2 - k1)
        out[name] = (float(np.max(np.abs(d1))) / scale, float(np.max(np.abs(d0))) / scale)
    print({k: f"default {v[0]:.2e}, extrapolated {v[1]:.2e}" for k, v in out.items()})
    bad = {k: v for k, v in out.items() if not (v[0] < TOL_LIMIT_DEFAULT_GAUGE and v[1] < TOL_LIMIT_EXTRAPOLATED)}
    assert not bad, bad


# measured on the reference stub: at kappa 1e-12 the largest difference 1.2e-7 (the winding's force, a net force that
# symmetry makes small, so the relative difference of its components is large), fields 2.1e-10, L_p and Gamma 8e-11,
# energy 1.1e-10; extrapolated to kappa = 0: 1.0e-7 (the same force), fields 5.7e-11, L_p 1.3e-13, energy 5.4e-12.
# Ten times the largest of each, under the ceilings 1e-4 and 1e-6.
TOL_LIMIT_DEFAULT_GAUGE = 1.2e-6
TOL_LIMIT_EXTRAPOLATED = 1.0e-6


# --------------------------------------------------------------------------- 2, 5, 6. saturating sphere, closed form
def sphere_check(solve, cid_coarse: str):
    p = CASES[cid_coarse]["params"]
    lw = law(cid_coarse)
    exact = nmr.ellipsoid_axial(lw, 1.0 / 3.0, p["B0"])
    B_in = exact["B_T"]
    errs = {}
    for mk in ("coarse", "fine"):
        cid = cid_coarse.replace("_coarse", f"_{mk}")
        res = solve(cid)
        check_newton(res)
        b = mean_B(res, INTERIOR)
        errs[mk] = {"B_in": abs(b[2] - B_in) / B_in, "s_B_in": (b[2] - B_in) / B_in, "B_perp": math.hypot(b[0], b[1]) / B_in}
        # reaction secant form (1/2) int nu_sec(B_tot) |curl u|^2 = (4 pi / 27) mu0 a^3 M^2 (1 + 2 mu0 nu_sec)
        M, H = exact["M_A_per_m"], exact["H_A_per_m"]
        E = 4 * math.pi / 27 * MU0 * p["R"] ** 3 * M * M * (1 + 2 * MU0 * H / B_in)
        st = res.data["static"]
        errs[mk]["secant_form"] = abs(st["reaction_secant_form_J"] - E) / E
        errs[mk]["s_secant_form"] = (st["reaction_secant_form_J"] - E) / E
    print(cid_coarse, "B_in", B_in, {k: {q: f"{v:.3e}" for q, v in e.items()} for k, e in errs.items()})
    return errs


SPHERE_FAST = "sphere_knee_1_coarse"


def test_saturating_sphere_against_the_closed_form_fast(solve):
    """The premerge representative: a knee-law sphere at B0 = 1 T (above the knee's onset at 0.668 T: B_in =
    2.332 T, M = 0.332 T / mu0 beyond saturation) on the coarse mesh, against the closed form."""
    res = solve(SPHERE_FAST)
    check_newton(res)
    p = CASES[SPHERE_FAST]["params"]
    B_in = nmr.ellipsoid_axial(law(SPHERE_FAST), 1.0 / 3.0, p["B0"])["B_T"]
    assert B_in == pytest.approx(2.332, abs=1e-6)
    b = mean_B(res, INTERIOR)
    print("B_in", b, "closed form", B_in)
    assert abs(b[2] - B_in) / B_in < TOL_SPHERE_FAST, (b, B_in)
    assert math.hypot(b[0], b[1]) / B_in < TOL_SPHERE_FAST, (b, B_in)


# this case's own error, measured on the reference stub: -2.97 % (B_in 2.2627 T), transverse 0.23 %; 1.5 times that.
# The law evaluated at the reaction field alone gives 2.719 T (+16.6 %, planted on the stub).
TOL_SPHERE_FAST = 0.045


# Discretization bounds, not regression bounds: 1.5 times the largest error measured over the eight cases on each mesh
# (interior field 9.21 % and 4.75 %, secant form 18.6 % and 9.22 %; the faceting error of order-1 meshes, the same
# on the linear path: SPEC section 13). The extrapolation 2 Q_fine - Q_coarse removes the first-order term; its
# measured remainder is at most 0.32 % (B_in) and 1.15 % (secant form): bounds about three times that.
TOL_SPHERE = {"coarse": 0.14, "fine": 0.072}
TOL_SECANT_FORM = {"coarse": 0.28, "fine": 0.14}
FLOOR_SPHERE = 1e-3
TOL_RICHARDSON = {"B_in": 0.01, "secant_form": 0.03}


@slow
@pytest.mark.parametrize("cid", [c for c in CASES if c.startswith("sphere_") and c.endswith("_coarse")])
def test_saturating_sphere_against_the_closed_form(solve, cid):
    """Knee law (mu_r 1000, B_sat 2 T) below, at the onset of, above and far above saturation (B0 = 0.3, 0.668, 1,
    3 T: B_in = 0.898204, 2.000000, 2.332000, 4.332000 T) and the continuously differentiable table law, on a mesh
    pair: the interior field and the reaction secant form against their closed forms, both converging."""
    e = sphere_check(solve, cid)
    for mk in ("coarse", "fine"):
        assert e[mk]["B_in"] < TOL_SPHERE[mk], e
        assert e[mk]["B_perp"] < TOL_SPHERE[mk], e
        assert e[mk]["secant_form"] < TOL_SECANT_FORM[mk], e
    for q in ("B_in", "secant_form"):
        assert e["fine"][q] < max(0.75 * e["coarse"][q], FLOOR_SPHERE), (q, e)
        # the faceting error of order-1 meshes falls at first order in the surface size (measured on the linear
        # sphere for mu_r 50, 100, 1000: B_in -9.2 %, -4.7 %, -2.1 % at 0.05, 0.025, 0.0125 m): the extrapolation
        # 2 Q_fine - Q_coarse (signed errors) removes it, leaving the second-order remainder
        assert abs(2 * e["fine"]["s_" + q] - e["coarse"]["s_" + q]) < TOL_RICHARDSON[q], (q, e)


def test_background_only_drive_converges_by_the_residual(solve):
    """No winding: the residual's reference norm is the background load, so the residual test can end the
    iteration (relative residual below 1e-10); with the winding load alone as the reference (zero here) it never
    could."""
    nl = check_newton(solve(SPHERE_FAST), residual_bound=1e-10)
    assert nl["history"][-1]["relative_residual"] > nl["relative_residual"]


def test_energy_outputs_with_a_background_and_a_law(solve):
    """With a background and a nonlinear law the stored energy is not defined (D1): static.energy_J and
    coupling.W_mag_J are present and null, g_factor is null, each benchmark has W_mag_at_req_J and cost null with a
    cost_note and no cost-optimal size, and the coded finding static.energy_undefined is in `findings` and, as
    "<code>: <message>", in `warnings` (the axisymmetric engine's keys and format)."""
    d = design(SPHERE_FAST)
    # a superconducting pickup ring gives the benchmark an amplitude (the energy keys are written with one, as for
    # every design); eta_A is a required field of a benchmark
    d["regions"].append({"name": "pickup_ring", "material": "nb", "surface_size": 0.01,
                         "solid": {"revolve": {"profile": {"rect": {"r": [0.14, 0.15], "z": [-0.005, 0.005]}}}}})
    d["pickup"] = {"type": "azimuthal", "conductor": "pickup_ring"}
    d["benchmarks"] = [{"name": "b", "Q": 1e6, "T": 0.01, "eta_A": 10}]
    res = solve(SPHERE_FAST + "+benchmark", d=d)
    D = res.data
    assert "energy_J" in D["static"] and D["static"]["energy_J"] is None
    assert D["static"]["reaction_secant_form_J"] > 0
    assert "W_mag_J" in D["coupling"] and D["coupling"]["W_mag_J"] is None
    assert D["coupling"]["g_factor"] is None
    for b in D["benchmarks"]:
        assert b["amplitude_scale"] > 0, b
        assert "W_mag_at_req_J" in b and b["W_mag_at_req_J"] is None, b
        assert "cost" in b and b["cost"] is None, b
        assert b["cost_note"].startswith("not defined") and "static.energy_undefined" in b["cost_note"], b
        assert "cost_optimal_size" not in b, b
        assert "background" in b["note"] and "nonlinear" in b["note"], b
    f = [x for x in D.get("findings", []) if x.get("code") == "static.energy_undefined"]
    assert len(f) == 1 and f[0]["kind"] == "warning" and f[0]["where"] == "/background", D.get("findings")
    assert "reaction_secant_form_J" in f[0]["hint"], f[0]
    assert coded_warning(res, f[0]), D["warnings"]
    assert not any("W_mag and cost exclude the background magnet" in w for w in D["warnings"]), D["warnings"]


# ----------------------------------------------------------------------------------- 10. tilted spheroid
@slow
def test_tilted_spheroid_against_the_two_equation_closed_form(solve):
    """A prolate spheroid (c/a = 2) whose axis is 30 degrees from the 1 T background: the interior field is uniform
    and not parallel to the background; its components along the axis and across it against the coupled closed form
    (2.409223 T along the axis, 0.917080 T across)."""
    cid = "spheroid_knee_tilted"
    p = CASES[cid]["params"]
    Nz, Nx = nmr.spheroid_demagnetizing_factors(p["c"] / p["a"])
    ref = nmr.spheroid_oblique(law(cid), Nz, Nx, p["B0"], math.radians(p["angle_deg"]))
    perp_ref, axis_ref = ref["B_T"]
    assert (perp_ref, axis_ref) == pytest.approx((0.917080, 2.409223), abs=1e-6)
    res = solve(cid)
    check_newton(res)
    th = math.radians(p["angle_deg"])
    n = np.array([math.sin(th), 0.0, math.cos(th)])
    q = np.array([-math.cos(th), 0.0, math.sin(th)])     # across the axis, in the plane of axis and field
    pts = [tuple(0.02 * s * v) for s in (-1, 0, 1) for v in (n, q, np.array([0, 1.0, 0]))]
    b = mean_B(res, pts)
    got = (float(b @ q), float(b @ n))
    err = max(abs(got[0] - perp_ref), abs(got[1] - axis_ref)) / math.hypot(perp_ref, axis_ref)
    print("spheroid (across, along)", got, "closed form", (perp_ref, axis_ref), "error", err, "B_y", b[1])
    assert err < TOL_SPHEROID
    assert abs(b[1]) < TOL_SPHEROID * math.hypot(perp_ref, axis_ref)


TOL_SPHEROID = 0.03   # measured 1.31 % (both components, surface 0.03 m); a discretization bound


# ---------------------------------------------------------------------- 3. shells against the independent solver
def shell_reference(cid: str, n_theta: int = 64):
    import nonlinear_shell_solver as nss
    p = CASES[cid]["params"]
    bg = nmr.Background.gradient(p["B0"], p["g"])
    return nss.solve_shell(law(cid), p["a"], p["b"], bg, n_theta=n_theta)


SHELL_POINTS = {"cavity_centre": (0.0, 0.0), "cavity_plus": (0.0, 0.04), "cavity_minus": (0.0, -0.04),
                "outside_axis": (0.0, 0.25), "outside_equator": (0.25, 0.0)}


def shell_compare(solve, cid: str, sol) -> dict:
    res = solve(cid)
    check_newton(res)
    names = list(SHELL_POINTS)
    pts3 = [(SHELL_POINTS[k][0], 0.0, SHELL_POINTS[k][1]) for k in names]
    b3 = B_at(res, pts3)
    rho = np.array([SHELL_POINTS[k][0] for k in names])
    z = np.array([SHELL_POINTS[k][1] for k in names])
    br, bz = sol.B_at(rho, z)
    scale = {"cavity": abs(bz[0]), "outside": abs(bz[3])}
    out = {}
    for i, k in enumerate(names):
        s = scale["cavity" if k.startswith("cavity") else "outside"]
        out[k] = math.hypot(b3[i, 0] - br[i], b3[i, 2] - bz[i]) / s
    g3 = (b3[1, 2] - b3[2, 2]) / 0.08
    gr = (bz[1] - bz[2]) / 0.08
    if CASES[cid]["params"]["g"] != 0:
        out["cavity_gradient"] = abs(g3 - gr) / abs(gr)
    return out


@pytest.mark.parametrize("law_", ["knee", "table"])
@pytest.mark.parametrize("bg", ["uniform", "gradient"])
@slow
def test_saturating_shell_against_the_independent_solver(solve, law_, bg):
    """A shell a = 0.12 m, b = 0.15 m, half of it saturated (knee) or across the table's steep part (table law),
    in 0.3 T (uniform) or 0.3 T with 0.6 T/m (gradient): the cavity field, its gradient and the field outside
    against the independent scalar-potential solver, on a mesh pair (both meshes within the bound, the fine one
    closer)."""
    coarse, fine = f"shell_{law_}_{bg}_coarse", f"shell_{law_}_{bg}_fine"
    sol = shell_reference(coarse)
    ec, ef = shell_compare(solve, coarse, sol), shell_compare(solve, fine, sol)
    print(coarse, {k: f"{v:.3e}" for k, v in ec.items()}, "\n", fine, {k: f"{v:.3e}" for k, v in ef.items()})
    # the cavity gradient, a difference of two order-1 samples 8 cm apart in a field shielded about fivefold, carries
    # the background's interpolation error O(h |grad B_bg|) of section 4.1 (measured 26 % and 32 % on the pair, not
    # converging): it is asserted at order 2 (test_saturating_shell_in_a_gradient_at_order_two)
    ec.pop("cavity_gradient", None)
    ef.pop("cavity_gradient", None)
    tol = TOL_SHELL[bg]
    assert max(ef.values()) < tol["fine"], ef
    assert max(ec.values()) < tol["coarse"], ec
    # the cavity converges under the pair; the outside points sit in vacuum elements of the volume size (0.12 m in
    # both meshes), whose piecewise-constant field is not refined by the pair: bounded, not required to fall
    cav = lambda e: max(v for k, v in e.items() if k.startswith("cavity"))
    assert cav(ef) < max(0.8 * cav(ec), tol["floor"]), (ec, ef)


# Discretization bounds: 1.5 times the largest relative error measured over knee and table (cavity points relative to
# the cavity field, which the shell shields about five- (knee) to threefold (table); outside points relative to the
# field there): uniform 20.6 % / 11.1 %, gradient 30.7 % / 18.9 % on the coarse / fine mesh.
TOL_SHELL = {"uniform": {"coarse": 0.31, "fine": 0.17, "floor": 1e-3},
             "gradient": {"coarse": 0.46, "fine": 0.28, "floor": 1e-3}}


@pytest.mark.parametrize("law_", ["table"])
@slow
def test_saturating_shell_in_a_gradient_at_order_two(solve, law_):
    """At order 2 the elements represent the reaction potential's quadratic -A_bg of the gradient background exactly,
    so the cavity carries no interpolation error of the background (section 4.1, cancellation): cavity, cavity
    gradient and outside agree with the independent solver to about 1 % (measured: table 0.36 %, 0.28 %, 0.17 %,
    gradient 1.34 %, outside 0.53 %, 0.44 %; the knee law, case shell_knee_gradient_order2, measured once at 0.45 %,
    gradient 0.85 %, outside 0.56 %, takes several times longer and is not run here)."""
    cid = f"shell_{law_}_gradient_order2"
    e = shell_compare(solve, cid, shell_reference(cid))
    print(cid, {k: f"{v:.3e}" for k, v in e.items()})
    assert max(e.values()) < TOL_SHELL_ORDER2, e


TOL_SHELL_ORDER2 = 0.03   # measured 1.34 % (the cavity gradient); a discretization bound


# ----------------------------------------------------------------- 4. background against the equivalent winding
def core_quantities(res) -> dict:
    D = res.data
    pk = D["pickup"]
    loss = pk["losses"]["surfaces"]
    # fields averaged over a few points (order-1 fields next to high-permeability iron are piecewise constant and
    # noisy pointwise); Psi is not compared (zero by symmetry, see QUANTITIES_LIMIT)
    core = [(0, 0, 0), (0.02, 0, 0.03), (-0.02, 0, -0.03), (0, 0.02, 0.05), (0, -0.02, -0.05), (0.03, 0.03, 0)]
    vac = [(0.12, 0, 0), (0, 0.12, 0), (-0.12, 0, 0), (0, 0, 0.15), (0, 0, -0.15)]
    return {"B_core": mean_B(res, core)[2], "B_vacuum": float(np.mean(np.linalg.norm(B_at(res, vac), axis=1))),
            "L_p_H": pk["L_p_H"],
            "Gamma_pickup_ring": loss["pickup_ring"]["Gamma"], "Gamma_cu_ring": loss["cu_ring"]["Gamma"],
            "Gamma_cu_ring_core": loss["cu_ring"]["Gamma_by_field_region"]["core"]}


@slow
def test_background_against_the_equivalent_winding(solve):
    """A saturating core driven by a solenoid and by the solenoid's vacuum field as a grid background (identical
    meshes): the total field in and next to the core, L_p (secant permeability of the iron at B_tot) and the
    surface-loss Gamma of a ring on the iron (surface-loss permeability at B_tot) agree to the difference that the
    same comparison shows for a linear core (the winding's field is discretized in one design and exact in the
    other); a law, secant or loss permeability evaluated at the reaction field alone misses by tens of percent."""
    diff = {}
    for law_ in ("linear", "knee"):
        qw, qb = core_quantities(solve(f"core_{law_}_winding")), core_quantities(solve(f"core_{law_}_background"))
        diff[law_] = {k: rel_diff(qb[k], qw[k]) for k in qw}
        print(law_, {k: f"{v:.3e}" for k, v in diff[law_].items()})
    check_newton(solve("core_knee_background"))
    pk = solve("core_knee_background").data["pickup"]
    # energy and fluxoid estimates of L_p use the same secant operator: they agree to the solver tolerance
    assert pk["L_p_from_flux_H"] == pytest.approx(pk["L_p_H"], rel=TOL_LP_TWO_WAYS)
    # the core saturates: B_tot in the core well above B_sat
    assert solve("core_knee_background").data["fields"]["by_region_T"]["core"] > 2.5
    for k, v in diff["knee"].items():
        assert v < max(TOL_CORE_FACTOR * diff["linear"][k], TOL_CORE_FLOOR), (k, diff)


# measured on the reference stub: the knee core's differences 0.07 % (B in the core), 0.09 % (vacuum), 0.06 % (L_p),
# 0.008 % and 0.28 % (Gamma of the two rings), 0.50 % (the Cu ring's core part); the linear core's 0.36 % and
# 0.08 % (B) and exactly 0 for L_p and Gamma (a linear core's pickup problem does not depend on the drive). The
# floor is four times the largest; the factor applies where the linear twin measures a difference.
TOL_LP_TWO_WAYS = 1e-6      # L_p from energy and from the fluxoid (8e-9 on the linear path on main)
TOL_CORE_FACTOR = 3.0
TOL_CORE_FLOOR = 0.02


# ----------------------------------------------------------- 12. quadratic convergence with a smooth law
def test_newton_converges_quadratically_with_a_smooth_law(solve):
    """The table law of this shell has a continuous dH/dB (its last secant is 1/mu0), so Newton with the exact
    tangent at B_tot converges quadratically: the order estimate q_k = log(r_k+1 / r_k) / log(r_k / r_k-1) of the
    relative residuals over full steps, while r_k+1 is above round-off (1e-13), reaches 1.7 (measured on
    the reference stub: 1.63, 1.83, 1.89 over the last three steps, residuals 1.5e-3, 2.5e-4, 1.4e-5, 6.9e-8, 3.0e-12).
    A tangent that is not the derivative of the residual (evaluated at the reaction field alone) converges linearly,
    q near 1, or stalls."""
    nl = check_newton(solve("shell_table_gradient_coarse"))
    r = [e["relative_residual"] for e in nl["history"]] + [nl["relative_residual"]]
    steps = [e["step"] for e in nl["history"]] + [1.0]
    q = [math.log(r[k + 1] / r[k]) / math.log(r[k] / r[k - 1]) for k in range(1, len(r) - 1)
         if r[k + 1] > 1e-13 and r[k] < r[k - 1] and steps[k] == 1.0 and steps[k - 1] == 1.0]
    print("residuals", r, "steps", steps, "order estimates", q)
    assert q and max(q) >= ORDER_QUADRATIC, (q, r)


ORDER_QUADRATIC = 1.7


# ------------------------------------------------------------------------- 13. rank invariance
@pytest.mark.skipif(not MPI, reason="starts 2 and 4 MPI ranks; set AXMP_MPI=1")
@slow
def test_rank_invariance(solve):
    """The saturating table-law shell on 1, 2 and 4 ranks, with the iron split between ranks (asserted from
    static.nonlinear.ranks_with_iron): converged states agree to the solver tolerance and the iteration counts within
    one (the line search compares rank-summed merits, whose summation order changes)."""
    cid = "shell_table_gradient_coarse"
    pts = [(0, 0, 0), (0, 0, 0.04), (0.135, 0, 0), (0, 0.135, 0.02), (0, 0, 0.25)]
    base = solve(cid)
    nl1 = check_newton(base)
    b1 = B_at(base, pts)
    for n in (2, 4):
        res = solve(cid, ranks=n)
        nl = check_newton(res)
        assert res.data["mesh"]["mpi_ranks"] == n
        assert nl["ranks_with_iron"] >= 2, nl
        assert abs(nl["newton_iterations"] - nl1["newton_iterations"]) <= 1, (nl, nl1)
        d = float(np.max(np.abs(B_at(res, pts) - b1)) / np.max(np.abs(b1)))
        dr = rel_diff(res.data["static"]["reaction_secant_form_J"], base.data["static"]["reaction_secant_form_J"])
        print(n, "ranks: field difference", d, "secant form", dr, "iterations", nl["newton_iterations"],
              nl1["newton_iterations"])
        assert d < TOL_RANKS and dr < TOL_RANKS


TOL_RANKS = 1e-8   # measured 1e-15 (fields) and 3e-14 (secant form) on the stub; 3.8e-11 on the linear path


@pytest.mark.skipif(not MPI, reason="starts 4 MPI ranks; set AXMP_MPI=1")
def test_grid_edge_refusal_is_reached_on_every_rank(tmp_path):
    """The grid-edge check reduces over ranks before it refuses: on 4 ranks, of which only some hold the elements
    that cross the edge, the solve ends with the coded refusal (no rank continues into a collective alone)."""
    d = design("edge_knee")
    with pytest.raises(axmp.AxionMultiPhysicsError) as ei:
        axmp.Design(d).solve(tmp_path / "e4", verbose=0, mpi_ranks=4)
    assert "grid" in str(ei.value) and "edge" in str(ei.value), str(ei.value)


# ---------------------------------------------------------- 15. superconductor next to saturating iron
def test_superconductor_next_to_saturating_iron(solve):
    """A superconducting sphere 4 cm from a saturating iron sphere in a uniform 1 T background: the total field
    vanishes inside the superconductor (its reaction DOFs are -Pi(A_bg), which order 1 represents exactly for a
    uniform background), the iron saturates, and the iron's axial force (the volume form of the Maxwell stress) agrees
    with the axisymmetric engine's on the same geometry to the discretization bound of this mesh; so does the
    superconductor's (the volume form of its Maxwell stress), and the two close."""
    res = solve("sc_next_to_iron")
    check_newton(res)
    inside = B_at(res, [(0, 0, 0.18), (0.02, 0, 0.18), (0, -0.02, 0.2), (0, 0, 0.16)])
    print("B inside the superconductor", inside)
    assert np.max(np.abs(inside)) < 1e-6
    assert res.data["fields"]["by_region_T"]["ball"] > 2.0          # the iron saturates
    fz = res.data["static"]["forces"]["magnetic_materials"]["ball"]["F_N"][2]
    print("iron axial force", fz, "axisymmetric reference", F_IRON_REFERENCE)
    assert abs(fz - F_IRON_REFERENCE) / abs(F_IRON_REFERENCE) < TOL_IRON_FORCE, fz
    fsc = res.data["static"]["forces"]["superconductors"]["scball"]["F_N"][2]
    print("superconductor axial force", fsc, "axisymmetric reference", F_SC_REFERENCE)
    assert abs(fsc - F_SC_REFERENCE) / F_SC_REFERENCE < TOL_IRON_FORCE, fsc
    assert abs(fsc + fz) < TOL_CLOSURE * abs(fz)


# The references: the axisymmetric engine on the same geometry, -2457 N on the iron (order 2, h = 4 mm and 2 mm) and
# +2457.29 N on the superconductor (order 2 at h = 4, 2, 1 mm and order 3 at 4, 2 mm agree to five digits; the two
# close to 4e-6 at order 3). Measured here (order 1, surface 0.03 m): -2035 N on the iron (-17 %; order 1 at 0.015 m
# -4.9 %, the force converges) and +2050 N on the superconductor (-16.6 %; -5.3 % at 0.015 m), the same error: the
# field's in the 4 cm gap at order 1. A discretization bound, 1.5 times this mesh's error. The two forces close to
# 0.7 % (1.5 % allowed); the surface integral of the superconductor's pressure, reported before the volume form, closed
# to 9.3 %.
F_IRON_REFERENCE = -2457.0
F_SC_REFERENCE = 2457.29
TOL_IRON_FORCE = 0.25
TOL_CLOSURE = 0.015


# ------------------------------------------------------------- 17. linear limit with a grid background
@slow
def test_linear_limit_grid_background_quadrature_rate(solve):
    """With a grid background (a coil's field: not a polynomial) the Newton path integrates the background with the
    residual's rule (2p + 1) and the linear-material path with MFEM's default for that load (2p), so the two differ
    by quadrature error. Non-circular check: without the gauge mass (gauge-free solves: no superconductor here, so
    AMS's singular mode works), the difference falls by at least RATE_GRID_LIMIT under one uniform refinement. Ten
    times the measured difference on each mesh is the regression bound."""
    pts = INTERIOR + [(0, 0, 0.13), (0.13, 0, 0)]
    d = {}
    for mk, nref in (("coarse", 0), ("fine", 1)):   # one uniform refinement: h exactly halved
        dk, dl = design("limit_grid_knee_coarse"), design("limit_grid_linear_coarse")
        dk["mesh"]["refinements"] = dl["mesh"]["refinements"] = nref
        k = solve(f"limit_grid_knee_coarse+r{nref}", GAUGE_FREE, d=dk)
        l = solve(f"limit_grid_linear_coarse+r{nref}", GAUGE_FREE, d=dl)
        check_newton(k)
        d[mk] = max(rel_diff(B_at(k, pts), B_at(l, pts)),
                    rel_diff(k.data["static"]["reaction_secant_form_J"], l.data["static"]["energy_J"]))
    print("grid linear limit: difference", d, "ratio", d["coarse"] / d["fine"])
    assert d["coarse"] / d["fine"] >= RATE_GRID_LIMIT, d
    assert d["coarse"] < TOL_GRID_LIMIT["coarse"] and d["fine"] < TOL_GRID_LIMIT["fine"], d


# measured: 2.24e-5 and 4.93e-6 under one uniform refinement (ratio 4.55, between h^2 and h^3;
# the secant form against the energy 3.06e-7 and 5.65e-8); a four times finer grid leaves them unchanged, so they are
# the quadrature error of the background load, not the grid's
RATE_GRID_LIMIT = 4.0
TOL_GRID_LIMIT = {"coarse": 2.2e-4, "fine": 4.9e-5}


# ---------------------------------------------------------------- 7. checks of the background (section 4.1)
def findings(res) -> list:
    return res.data.get("findings", [])


def coded_warning(res, f: dict) -> bool:
    """A finding of a design with a background and a law is mirrored to `warnings` as "<code>: <message>"."""
    return f"{f['code']}: {f['error']}" in res.data["warnings"]


def codes(res) -> list:
    return [f.get("code") for f in findings(res)]


def test_grid_edge_in_nonlinear_iron_is_refused(tmp_path):
    """D14: a nonlinear region crossing the edge of a grid background (where the background drops to zero: a
    current sheet nu_vac B_t inside the iron) is refused with a code, where and the sheet's size."""
    with pytest.raises(axmp.AxionMultiPhysicsError) as ei:
        axmp.Design(design("edge_knee")).solve(tmp_path / "edge", verbose=0)
    e = ei.value
    assert e.code == "background.grid_edge_in_magnetic_region", (e.code, str(e))
    assert e.where == "/background", e.where
    (r,) = e.details["regions"]
    assert r["region"] == "ball" and "'ball'" in str(e), (e.details, str(e))
    assert r["tangential_B_T"] == pytest.approx(0.5, rel=1e-9), r
    assert r["sheet_current_A_per_m"] == pytest.approx(CASES["edge_knee"]["params"]["sheet_A_per_m"], rel=1e-9), r


def test_grid_edge_in_a_linear_region_is_a_finding(solve):
    """The same with a linear region still solves (it did before) and gains the coded finding, with the sheet's
    size, in `findings` only (not in `warnings`: an existing design gains no warning)."""
    res = solve("edge_linear")
    f = [x for x in findings(res) if x.get("code") == "background.grid_edge_in_magnetic_region"]
    assert len(f) == 1 and f[0]["kind"] == "warning" and f[0]["where"] == "/background", findings(res)
    (r,) = f[0]["details"]["regions"]
    assert r["region"] == "ball"
    assert r["sheet_current_A_per_m"] == pytest.approx(CASES["edge_linear"]["params"]["sheet_A_per_m"], rel=1e-9)
    assert not any("background.grid_edge" in w for w in res.data["warnings"]), res.data["warnings"]


def test_bilinear_grid_with_nonlinear_iron_is_refused(tmp_path):
    with pytest.raises(axmp.AxionMultiPhysicsError) as ei:
        axmp.Design(design("bilinear_knee")).solve(tmp_path / "bil", verbose=0)
    assert ei.value.code == "background.bilinear_grid", (ei.value.code, str(ei.value))
    assert ei.value.where == "/background/interpolation", ei.value.where


def test_bilinear_grid_with_a_linear_region_is_a_finding(solve):
    res = solve("bilinear_linear")
    f = [x for x in findings(res) if x.get("code") == "background.bilinear_grid"]
    assert len(f) == 1 and f[0]["kind"] == "warning" and f[0]["where"] == "/background/interpolation", findings(res)
    assert not any("background.bilinear_grid" in w for w in res.data["warnings"]), res.data["warnings"]


def test_no_finding_inside_a_hermite_grid(solve):
    """A sphere well inside a Hermite grid of a harmonic field: no grid-edge, bilinear or curl-free finding (the
    gradient background is tabulated exactly and its load integrated exactly: the curl-free indicator is round-off);
    the linear design's results have no `findings` key at all (as before). The cancellation indicator may fire: at
    order 1 the interpolant of the quadratic A_bg misses B_bg by O(h |grad B_bg|), about 3 % of the sphere's field."""
    nl = solve("inside_knee")
    check_newton(nl)
    bad = {"background.grid_edge_in_magnetic_region", "background.bilinear_grid", "background.not_curl_free"}
    assert not bad & set(codes(nl)), findings(nl)
    assert "findings" not in solve("inside_linear").data


def test_background_not_curl_free_is_reported_for_nonlinear_iron_only(solve):
    """A divergence-free background that is not curl-free (B_z = B0 (1 + (r/L)^2)) drives a spurious current inside
    the iron. With a nonlinear law the coded warning background.not_curl_free names the region and the current
    density, sheet and field (threshold 1e-2 of the named cavity's RMS field); a linear design gains nothing."""
    res = solve("notcurlfree_knee")
    check_newton(res)
    f = [x for x in findings(res) if x.get("code") == "background.not_curl_free"]
    assert len(f) == 1 and f[0]["kind"] == "warning" and f[0]["where"] == "/background", findings(res)
    (r,) = f[0]["details"]["regions"]
    assert r["region"] == "shell", r
    assert r["field_T"] > 1e-2 * r["reference_field_T"], r
    assert r["field_T"] == pytest.approx(MU0_ENGINE * r["sheet_current_A_per_m"], rel=1e-12), r
    # the reference is the named cavity's RMS field (shielded), well below the background
    assert r["reference_field_T"] < 0.3 and r["reference_region"] == "cavity", r
    # the curl of B_z = B0 (1 + (r/L)^2) is 2 B0 r / L^2 along phi: at most 1.0 T/m in the wall (r <= 0.15 m), less
    # towards the poles, so mu0 J lies below 1 T/m and well above a tenth of it
    assert 0.1 < MU0 * r["current_density_A_per_m2"] < 1.0, r
    assert coded_warning(res, f[0]), res.data["warnings"]
    assert "background.not_curl_free" not in codes(solve("notcurlfree_linear"))
    # a harmonic gradient background on the same shell: below the threshold
    assert "background.not_curl_free" not in codes(solve("shell_knee_gradient_coarse"))


def test_cancellation_indicator(solve):
    """An unsaturated shell (mu_r 1000) shields its cavity by about 100; in a gradient background the reaction
    potential must cancel -A_bg there, which order-1 elements represent only to O(h |grad B_bg|): the coded warning
    background.cancellation reports the named cavity's relative error (threshold 1e-2). In a uniform background
    -A_bg is linear and represented exactly: no warning."""
    res = solve("cancellation_gradient")
    check_newton(res)
    f = [x for x in findings(res) if x.get("code") == "background.cancellation"]
    assert len(f) == 1 and f[0]["kind"] == "warning" and f[0]["where"] == "/background", findings(res)
    regs = {r["region"]: r["relative_error"] for r in f[0]["details"]["regions"]}
    assert regs.get("cavity", 0) > 1e-2, regs
    assert coded_warning(res, f[0]), res.data["warnings"]
    assert "background.cancellation" not in codes(solve("cancellation_uniform"))


def cancellation_by_region(res) -> dict:
    """{region (None: the unnamed vacuum): the largest patch value} from static.background_checks."""
    return {r["region"]: r["max"] for r in res.data["static"]["background_checks"]["cancellation"]["regions"]}


@slow
@pytest.mark.parametrize("variant", ["coarse", "fine", "order2"])
def test_cancellation_is_quiet_where_nothing_is_shielded(solve, variant):
    """The core inside the tabulated field of a solenoid whose winding volume is the region 'coil': in the winding the
    background carries its own curl and changes sign, and the core's smooth return field locally opposes it, but
    nothing there is shielded (|B_tot| is not below half |B_bg|): the indicator counts shielded patches only and stays
    quiet in the coil on the test's mesh, on a mesh of half the surface size and at order 2 (without the shielding
    condition it read 0.040, 0.121 and 0.012 there while the field's error was 1.5 %, 0.5 % and 0.4 %). Next to the
    superconducting pickup ring, where the reaction does cancel the background, it fires (order 1)."""
    d = design("core_knee_background")
    if variant == "fine":
        d["mesh"]["surface_size"] = 0.01
    if variant == "order2":
        d["mesh"]["order"] = 2
    res = solve(f"core_knee_background+{variant}", d=d, ranks=4 if MPI and variant != "coarse" else 1)
    check_newton(res)
    by = cancellation_by_region(res)
    print(variant, by)
    assert by.get("coil", 0.0) < 1e-2, by
    if variant == "coarse":
        f = [x for x in findings(res) if x.get("code") == "background.cancellation"]
        assert len(f) == 1, findings(res)
        det = f[0]["details"]
        assert det["region"] is None and det["max"] > 1e-2, det          # the unnamed vacuum
        assert 0.07 < det["r_m"] < 0.10 and abs(det["z_m"]) < 0.03, det  # at the pickup ring (r 0.08-0.09 m)


@slow
def test_cancellation_fires_in_the_bore_of_an_open_shield(solve):
    """An open-ended iron tube (r 0.18-0.20 m, |z| <= 0.4 m, mu_r 1e4) in the gradient background of the cancellation
    design, its bore not named: the indicator looks at the unnamed air too and fires inside the bore at order 1."""
    d = design("cancellation_gradient")
    d["materials"]["fe"] = {"kind": "iron", "bh": "knee", "mu_r": 1e4, "B_sat": 2.0}
    d["regions"] = [{"name": "tube", "material": "fe",
                     "solid": {"revolve": {"profile": {"rect": {"r": [0.18, 0.2], "z": [-0.4, 0.4]}}}}}]
    d["mesh"] = {"size": 0.08, "surface_size": 0.02, "order": 1}
    res = solve("open_shield", d=d)
    check_newton(res)
    f = [x for x in findings(res) if x.get("code") == "background.cancellation"]
    assert len(f) == 1, findings(res)
    det = f[0]["details"]
    print("open shield", det)
    assert det["region"] is None and det["r_m"] < 0.18 and abs(det["z_m"]) < 0.4, det


@slow
def test_cancellation_leaves_out_the_grid_edge_in_a_shielded_volume(solve):
    """A grid (uniform 0.5 T, r <= 0.4 m, -0.4 <= z <= 0.2 m) whose top edge passes through the cavity of a closed
    superconducting shell (centre z = 0.2 m, radii 0.10-0.12 m), which shields it; a knee-law sphere well inside the grid
    makes the design one with a law. At the edge A_bg jumps to zero, which the interpolant spreads over one element, in
    a shielded volume: the patches with a point outside the grid are left out (that jump is the grid's truncation, not
    a shielding error), and inside the grid a uniform field's interpolant is exact, so nothing fires."""
    n_r, n_z, h = 9, 13, 0.05
    grid = {"type": "grid", "r": [h * i for i in range(n_r)], "z": [-0.4 + h * i for i in range(n_z)],
            "Br": [0.0] * (n_r * n_z), "Bz_grid": [0.5] * (n_r * n_z), "scale": 1.0, "interpolation": "hermite"}
    sph = lambda c, r: {"sphere": {"center": c, "radius": r}}
    d = {"schema": "axionmultiphysics.design/1", "name": "edge_in_shielded_cavity", "symmetry": "3d",
         "materials": {"fe": {"kind": "iron", "bh": "knee", "mu_r": 1000.0, "B_sat": 1.5}},
         "regions": [{"name": "ball", "solid": sph([0.0, 0.0, -0.2], 0.04), "material": "fe"},
                     {"name": "scshell", "solid": {"difference": [sph([0.0, 0.0, 0.2], 0.12), sph([0.0, 0.0, 0.2], 0.10)]},
                      "material": "nb"}],
         "background": grid, "mesh": {"size": 0.1, "surface_size": 0.025, "order": 1}}
    res = solve("edge_in_shielded_cavity", d=d)
    check_newton(res)
    canc = res.data["static"]["background_checks"]["cancellation"]
    print("grid edge in a shielded cavity", canc)
    assert "background.cancellation" not in codes(res), findings(res)
    assert canc["max"] < 1e-2, canc


# ------------------------------------------------- the material rule of the grid edge and the reported checks
# The edge is decided on the material, per element and per interior face, not per region; magnetic material wholly
# outside the grid is reported; the checks' values are written to static.background_checks whether or not they fire.
def edge_variant(regions: dict, mesh=None) -> dict:
    """edge_knee's grid (uniform 0.5 T tabulated for r <= 0.05 m, |z| <= 0.4 m) with other magnetic regions: each a
    revolved rectangle {name: (r0, r1, material)} spanning |z| <= 0.08 m."""
    d = design("edge_knee")
    d["materials"]["lin"] = {"kind": "linear", "mu_r": 100.0}
    d["regions"] = [{"name": n, "material": m,
                     "solid": {"revolve": {"profile": {"rect": {"r": [r0, r1], "z": [-0.08, 0.08]}}}}}
                    for n, (r0, r1, m) in regions.items()]
    d["mesh"] = mesh or {"size": 0.12, "surface_size": 0.03, "order": 1}
    return d


def test_grid_edge_along_a_region_interface_is_refused(tmp_path):
    """The same iron as two regions whose interface lies on the grid's edge (r = 0.05 m): the sheet sits inside iron
    as much as with one region, and both regions are named; iron inside next to a linear region outside likewise."""
    for regions in ({"inner": (0.0, 0.05, "fe"), "outer": (0.05, 0.1, "fe")},
                    {"inner": (0.0, 0.05, "fe"), "outer": (0.05, 0.1, "lin")}):
        with pytest.raises(axmp.AxionMultiPhysicsError) as ei:
            axmp.Design(edge_variant(regions)).solve(tmp_path / "iface", verbose=0)
        e = ei.value
        assert e.code == "background.grid_edge_in_magnetic_region", (e.code, str(e))
        names = {r["region"] for r in e.details["regions"]}
        assert names == {"inner", "outer"}, e.details
        for r in e.details["regions"]:
            assert r["tangential_B_T"] == pytest.approx(0.5, rel=1e-9), r


def test_grid_edge_on_a_planar_interface_is_refused(tmp_path):
    """Two iron regions stacked along z whose planar interface lies on the grid's top edge (z = 0.4 m): no element has
    points on both sides, so only the faces between the regions carry the cut (the face rule)."""
    d = design("edge_knee")
    d["regions"] = [{"name": n, "material": "fe",
                     "solid": {"revolve": {"profile": {"rect": {"r": [0.0, 0.04], "z": z}}}}}
                    for n, z in (("lower", [0.3, 0.4]), ("upper", [0.4, 0.5]))]
    d["mesh"] = {"size": 0.12, "surface_size": 0.02, "order": 1}
    with pytest.raises(axmp.AxionMultiPhysicsError) as ei:
        axmp.Design(d).solve(tmp_path / "plane", verbose=0)
    e = ei.value
    assert e.code == "background.grid_edge_in_magnetic_region", (e.code, str(e))
    assert {r["region"] for r in e.details["regions"]} == {"lower", "upper"}, e.details


def test_iron_ending_at_the_grid_edge_is_not_cut(solve):
    """Iron that ends exactly at the grid's edge (a cylinder of the grid's radius 0.05 m: its faceted surface has its
    vertices on the edge, its interior inside), with vacuum beyond: no magnetic material lies across the edge, so the
    design solves with neither a grid-edge nor an outside-grid finding."""
    res = solve("edge_knee+flush", d=edge_variant({"core": (0.0, 0.05, "fe")}))
    check_newton(res)
    bad = {"background.grid_edge_in_magnetic_region", "background.magnetic_region_outside_grid"}
    assert not bad & set(codes(res)), findings(res)


def test_weakly_magnetic_law_in_a_strong_background_converges(solve):
    """A knee law of initial mu_r 1.001 (B_sat 0.9995 T) in 1 T: the reaction is a millionth of the background inside
    the material, so the merit's two law terms w(B_tot) and w(B_bg) cancel to that share; the line search's round-off
    allowance counts their size and Newton converges in a few steps (without it the merit's noise stalled the search
    at the iteration cap)."""
    d = design(SPHERE_FAST)
    d["materials"]["fe"] = {"kind": "iron", "bh": "knee", "mu_r": 1.001, "B_sat": 0.9995}
    res = solve(SPHERE_FAST + "+weak", d=d)
    nl = check_newton(res)
    assert nl["newton_iterations"] <= 5, nl


def test_pieces_without_material_at_the_edge_are_not_refused(solve):
    """A region of two separate pieces, one inside the grid and one wholly outside, with no material at the edge, is
    not cut, and its material outside the grid is reported ("a part of it"); iron wholly outside the grid is reported
    (it sees no background), mirrored to warnings."""
    d = edge_variant({"core": (0.0, 0.03, "fe")})
    d["regions"][0]["solid"] = {"union": [d["regions"][0]["solid"],
                                          {"revolve": {"profile": {"rect": {"r": [0.2, 0.25], "z": [-0.08, 0.08]}}}}]}
    res = solve("edge_knee+pieces", d=d)
    check_newton(res)
    assert "background.grid_edge_in_magnetic_region" not in codes(res), findings(res)
    f0 = [x for x in findings(res) if x.get("code") == "background.magnetic_region_outside_grid"]
    assert len(f0) == 1 and f0[0]["details"]["regions"] == ["core"], findings(res)
    assert "a part of it" in f0[0]["error"], f0[0]
    d2 = edge_variant({"core": (0.0, 0.03, "fe"), "far": (0.2, 0.25, "fe")})
    res2 = solve("edge_knee+far", d=d2)
    check_newton(res2)
    f = [x for x in findings(res2) if x.get("code") == "background.magnetic_region_outside_grid"]
    assert len(f) == 1 and f[0]["kind"] == "warning" and f[0]["where"] == "/background", findings(res2)
    assert f[0]["details"]["regions"] == ["far"] and "all of it" in f[0]["error"], f[0]
    assert coded_warning(res2, f[0]), res2.data["warnings"]
    assert "background.grid_edge_in_magnetic_region" not in codes(res2), findings(res2)
    # a linear design gains the same finding in `findings` only (it solved before; no new warning)
    res3 = solve("edge_knee+far_linear", d=edge_variant({"core": (0.0, 0.03, "lin"), "far": (0.2, 0.25, "lin")}))
    f3 = [x for x in findings(res3) if x.get("code") == "background.magnetic_region_outside_grid"]
    assert len(f3) == 1 and f3[0]["details"]["regions"] == ["far"], findings(res3)
    assert not any("magnetic_region_outside_grid" in w for w in res3.data["warnings"]), res3.data["warnings"]


def test_background_checks_are_reported(solve):
    """The checks' values are in static.background_checks whether or not they fire, in the axisymmetric engine's
    schema: the threshold; per magnetic region the curl-free load with the reference field and the region it comes
    from (or why it is not evaluated); the cancellation indicator's largest patch value, its place and region (None:
    the unnamed vacuum), and per region. In the iron sphere in a gradient nothing is shielded (the reaction adds to the
    background), so no patch counts and nothing fires."""
    res = solve("inside_knee")
    bc = res.data["static"]["background_checks"]
    assert bc["threshold"] == 1e-2, bc
    ncf = bc["not_curl_free"]
    assert ncf["reference_field_T"] > 0 and ncf["reference_region"] == "ball", ncf
    assert "magnetic region" in ncf["reference"], ncf
    (r,) = ncf["regions"]
    assert r["region"] == "ball", r
    if r["evaluated"]:
        assert set(r) >= {"current_density_A_per_m2", "sheet_current_A_per_m", "field_T", "reference_field_T",
                          "reference_region"}, r
    else:
        assert r["why"], r
    canc = bc["cancellation"]
    assert set(canc) >= {"max", "regions"}, canc
    assert canc["max"] == max([x["max"] for x in canc["regions"]] or [0.0]), canc
    assert cancellation_by_region(res).get("ball", 0.0) < 1e-2, canc
    assert "background.cancellation" not in codes(res), findings(res)
    # a named quiet region is the curl-free reference
    ncf2 = solve("notcurlfree_knee").data["static"]["background_checks"]["not_curl_free"]
    assert ncf2["reference_region"] == "cavity" and "named non-magnetic region" in ncf2["reference"], ncf2


def test_symmetry_planes_never_reach_the_static_solve(tmp_path):
    """mesh.symmetry is refused without fullwave.rf_only, which computes no static field, so a symmetry-reduced mesh
    never meets the static solve with a background and iron; the refusal is the existing one, unchanged."""
    d = design("inside_knee")
    d["mesh"]["symmetry"] = [{"name": "sym_y", "axis": "y", "side": 1, "type": "pmc"}]
    with pytest.raises(axmp.AxionMultiPhysicsError, match="named symmetry, custom domains and mesh import require "
                                                          "fullwave.rf_only"):
        axmp.Design(d).solve(tmp_path / "sym", verbose=0)


# --------------------------------------------------------------------- 14. the gauge-bias warning
def gauge_record() -> dict:
    p = ROOT / "benchmarks" / "records" / "gauge_bias_3d.json"
    assert p.exists(), "run python benchmarks/gauge_bias_3d.py (the record of the gauge-bias measurement)"
    return json.loads(p.read_text())


def test_gauge_bias_record():
    """The measurement (benchmarks/gauge_bias_3d.py) is recorded: the bias against gauge-free solves is linear in
    kappa; the engine's one-solve estimate agrees with it; the iron's own mass is not the mechanism (the linear twin
    has nearly the same bias); the bias grows with the cavity's refinement; the estimate in the cavity's region (its
    shielded patches, of vacuum elements) is the bias at the cavity's centre; the two nested shells, which a law fitted
    to single shells put about 260 times too low, exceed the threshold 1e-6 at the default kappa and carry the
    warning, and the ordinary single shells do not."""
    rec = gauge_record()
    cs = rec["cases"]
    assert set(cs) == {"mu5e4_centred", "mu5e4_displaced", "mu1e3_centred", "mu5e4_centred_fine",
                       "mu5e4_cavity_refined", "mu5e4_linear", "two_shells_mu5e4"}, set(cs)
    assert rec["threshold"] == 1e-6
    for name, e in cs.items():
        for k in ("1e-12", "1e-11", "1e-10"):
            assert e["runs"][k]["ok"], (name, k)
        assert e["reference"].startswith("gauge-free"), (name, e["reference"])
        assert 7 < e["linearity_ratio_1e-10_over_1e-11"] < 13, (name, e["linearity_ratio_1e-10_over_1e-11"])
        if name == "mu5e4_linear":
            assert e["estimate"]["1e-10"] is None, e["estimate"]   # no law: no estimate
            continue
        cavity = max(r["max"] for r in e["runs"]["1e-10"]["gauge"]["regions"] if r["region"] in (None, "cavity"))
        r = cavity / e["bias"]["1e-10"]["cavity"]
        assert ESTIMATE_OVER_BIAS[0] < r < ESTIMATE_OVER_BIAS[1], (name, r)
        assert e["estimate"]["1e-10"] >= cavity, (name, e["estimate"])
        for k in ("1e-12", "1e-11", "1e-10"):  # the warning fires exactly when the estimate exceeds the threshold
            assert e["warning"][k] == (e["estimate"][k] > rec["threshold"]), (name, k, e["estimate"][k], e["warning"])
    b = lambda n, k="1e-10": cs[n]["bias"][k]["max"]
    assert 0.5 < b("mu5e4_linear") / b("mu5e4_centred") < 2, (b("mu5e4_linear"), b("mu5e4_centred"))
    assert b("mu5e4_cavity_refined") > 3 * b("mu5e4_centred")
    assert b("two_shells_mu5e4", "1e-12") > 1e-6 and cs["two_shells_mu5e4"]["warning"]["1e-12"]
    for n in ("mu5e4_centred", "mu5e4_displaced", "mu1e3_centred", "mu5e4_centred_fine", "mu5e4_cavity_refined"):
        assert not cs[n]["warning"]["1e-12"], (n, cs[n]["estimate"]["1e-12"])


# the engine's estimate in the cavity's region (the largest over its shielded patches) against the measured bias at
# the cavity's centre (kappa 1e-10, where both are linear in kappa): measured 0.99 to 1.011 over the six cases with
# a law
ESTIMATE_OVER_BIAS = (0.9, 1.1)


def test_gauge_bias_warning(solve):
    """The engine's first-order estimate of the gauge bias (one more linear solve) is reported in
    static.nonlinear.gauge for every design with a background and a law, whether or not it warns; with the gauge
    refresh forbidden (solver.static.gauge_refresh 0) the coded warning static.gauge_bias fires exactly when it exceeds
    the threshold 1e-6, with the estimate, kappa and its place in the details, mirrored to warnings: not for the single
    shell at the default kappa (2.6e-8), for it at kappa 1e-10. By default the refresh runs automatically above the
    threshold and removes the bias: the single shell at kappa 1e-10 then does not warn. A design without a background
    has neither."""
    seen = {}
    forbid = lambda cid: dict(design(cid), solver={"static": {"gauge_refresh": 0}})
    for mu in (5e4, 100.0):
        for kappa in ("1e-12", "1e-10"):
            res = solve(f"gauge_shell_mu{mu:g}", {"AXMP_GAUGE": kappa}, d=forbid(f"gauge_shell_mu{mu:g}"))
            check_newton(res)
            g = res.data["static"]["nonlinear"]["gauge"]
            assert g["kappa"] == float(kappa) and g["threshold"] == 1e-6, g
            assert set(g) >= {"estimated_relative_bias", "region", "regions", "method"}, g
            est = g["estimated_relative_bias"]
            assert est == max(r["max"] for r in g["regions"]), g
            f = [x for x in findings(res) if x.get("code") == "static.gauge_bias"]
            seen[(mu, kappa)] = (est, bool(f))
            if est > g["threshold"]:
                assert len(f) == 1 and f[0]["kind"] == "warning" and f[0]["where"] == "/background", findings(res)
                det = f[0]["details"]
                assert det["estimated_relative_bias"] == est and det["kappa"] == float(kappa), det
                assert det["threshold"] == 1e-6 and det["region"] == g["region"], det
                assert coded_warning(res, f[0]), res.data["warnings"]
            else:
                assert not f, findings(res)
    print("gauge warning:", seen)
    # the record's centred shell is this design: the estimate is the same, and comes from a shielded patch of the
    # unnamed cavity (its RMS over the whole unnamed vacuum is 5e-12, over the shell 4e-9)
    g5 = solve("gauge_shell_mu50000", {"AXMP_GAUGE": "1e-12"}).data["static"]["nonlinear"]["gauge"]
    assert g5["region"] is None and math.hypot(g5["r_m"], g5["z_m"]) < 0.12, g5
    rec = gauge_record()["cases"]["mu5e4_centred"]["estimate"]["1e-12"]
    assert g5["estimated_relative_bias"] == pytest.approx(rec, rel=1e-3), (g5["estimated_relative_bias"], rec)
    est5, warned5 = seen[(5e4, "1e-10")]
    assert warned5 and est5 == pytest.approx(100 * seen[(5e4, "1e-12")][0], rel=0.05), seen   # linear in kappa
    assert not seen[(5e4, "1e-12")][1] and not seen[(100.0, "1e-12")][1], seen   # ordinary shells: no warning
    auto = solve("gauge_shell_mu50000", {"AXMP_GAUGE": "1e-10"})     # the default: the automatic refresh
    ga = auto.data["static"]["nonlinear"]
    assert ga["gauge_refresh"]["stages"] and ga["gauge"]["estimated_relative_bias"] < 1e-6, ga["gauge_refresh"]
    assert not [x for x in findings(auto) if x.get("code") == "static.gauge_bias"], findings(auto)
    d = solve("iron_no_background").data
    assert "gauge" not in d["static"]["nonlinear"]
    assert not [x for x in d.get("findings", []) if x.get("code") == "static.gauge_bias"]


# ------------------------------------------------------------- history without a background (declared change)
def test_history_without_a_background(solve):
    """Every 3D iron solve records its Newton history; without a background the line search is the Armijo search too
    (D13), named in the results."""
    res = solve("iron_no_background")
    nl = res.data["static"]["nonlinear"]
    assert nl["converged"] and nl["line_search"] == "armijo", nl
    h = nl["history"]
    assert len(h) == nl["newton_iterations"] and nl["ranks_with_iron"] == 1
    for k, e in enumerate(h):
        assert e["iter"] == k and e["accepted_by"] in ("merit", "residual"), e
        assert e["step"] == 2.0 ** -e["halvings"], e
        if k > 0:
            assert e["merit_J"] == pytest.approx(h[k - 1]["merit_after_J"], rel=1e-13)
    assert "energy_J" in res.data["static"] and res.data["static"]["energy_J"] > 0
    assert "reaction_secant_form_J" not in res.data["static"]


# ------------------------------------------------------------------------------------- adaptive refinement (consumers)
def test_adapt_watches_the_secant_form_in_place_of_W_mag(solve):
    """Adaptive refinement of a design with a background and a law, default watch list: W_mag is not defined, so the
    reaction's secant form takes its place (a finding at /mesh/adapt/watch, mirrored to warnings); the rows carry
    W_mag_J as null and the secant form, which changes between cycles and holds the loop (the sphere has no pickup:
    Psi = L_p = 0). Before, the loop stopped on the null W_mag."""
    d = design(SPHERE_FAST)
    d["mesh"]["adapt"] = {"cycles": 1}
    res = solve(SPHERE_FAST + "+adapt", d=d)
    ad = res.data["adapt"]
    assert ad["watch"] == ["Psi", "L_p", "reaction_secant_form"], ad["watch"]
    assert len(ad["history"]) == 2, ad["history"]
    for row in ad["history"]:
        assert "W_mag_J" in row and row["W_mag_J"] is None, row
        assert row["reaction_secant_form_J"] > 0, row
    c = ad["history"][1]["max_relative_change"]
    assert c is not None and 0 < c < 1, ad["history"]
    assert "reason" not in ad, ad
    f = [x for x in findings(res) if x.get("code") == "static.energy_undefined" and x["where"] == "/mesh/adapt/watch"]
    assert len(f) == 1 and f[0]["kind"] == "warning", findings(res)
    assert coded_warning(res, f[0]), res.data["warnings"]


def test_adapt_explicit_W_mag_is_refused(tmp_path):
    """A watch list that names W_mag is refused before anything is solved."""
    d = design(SPHERE_FAST)
    d["mesh"]["adapt"] = {"cycles": 1, "watch": ["Psi", "W_mag"]}
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(d).solve(tmp_path / "adapt_wmag", verbose=0)
    assert e.value.code == "static.energy_undefined" and e.value.where == "/mesh/adapt/watch", (e.value.code, str(e.value))


def test_adapt_with_nothing_to_converge_does_not_report_convergence(solve):
    """The same design watching only quantities that are zero (Psi, L_p: no pickup) cannot converge: the loop stops
    at the first comparison, `converged` is false and `reason` says so, with a warning."""
    d = design(SPHERE_FAST)
    d["mesh"]["adapt"] = {"cycles": 3, "watch": ["Psi", "L_p"]}
    res = solve(SPHERE_FAST + "+adapt_zero", d=d)
    ad = res.data["adapt"]
    assert ad["converged"] is False and "nothing to converge" in ad["reason"], ad
    assert len(ad["history"]) == 2 and ad["history"][1]["max_relative_change"] is None, ad["history"]
    assert any("nothing to converge" in w for w in res.data["warnings"]), res.data["warnings"]
    assert not [x for x in findings(res) if x["where"] == "/mesh/adapt/watch"], findings(res)


def test_cases_file_is_generated():
    """cases.json is what make_cases.py writes (no hand edits)."""
    gen = ROOT / "tests" / "data" / "background_nonlinear_3d" / "make_cases.py"
    p = subprocess.run([sys.executable, "-c", f"import runpy; m = runpy.run_path({str(gen)!r}); print(m['json'].dumps("
                        "{'format': 'axionmultiphysics.test_cases/1', 'generator': "
                        "'tests/data/background_nonlinear_3d/make_cases.py', 'cases': m['cases']()}, indent=1))"],
                       capture_output=True, text=True, check=True)
    assert p.stdout == (ROOT / "tests" / "data" / "background_nonlinear_3d" / "cases.json").read_text()
