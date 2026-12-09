"""The independent scalar-potential solver for a saturating spherical shell (benchmarks/nonlinear_shell_solver.py).

Pure Python (numpy, scipy), coarse grids, about 30 s (the two premerge lines take one second). Its own checks, by kind:
- against closed forms: the linear shell in a uniform field (Jackson 5.12) and in a gradient (the exact response of
  the order-2 multipole), at the expected order of convergence; the saturating solid sphere against the ellipsoid
  closed form (the uniformly magnetized sphere, nonlinear);
- self-convergence of the saturating shell in a uniform and in a gradient background;
- the parts of the method: the exterior radius and the number of exterior orders do not matter beyond the
  discretization error, the initial guess does not matter, the merit function is the residual's potential, a uniform
  background excites odd orders only, a linear problem superposes.
The convergence study at finer grids is benchmarks/records/nonlinear_shell_solver.json."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import nonlinear_magnetic_reference as nm  # noqa: E402
import nonlinear_shell_solver as ns  # noqa: E402

MU0 = 4e-7 * math.pi
KNEE = nm.KneeLaw(1000.0, 2.0)
A, B = 0.8, 1.0


def _cavity_B(s):
    return s.cavity_coefficients(4)[1]


# ----------------------------------------------------------------------------------------- closed forms
@pytest.mark.parametrize("order,min_rate", [(1, 3.0), (2, 10.0)])
def test_linear_shell_uniform_field_converges_to_the_closed_form(order, min_rate):
    """B at the cavity centre of a mu_r = 1000 shell (a/b = 0.8). The error must fall by the order's rate when the
    grid is halved: about 4 at order 1 (h^2), about 16 at order 2 (h^4, the cavity value is an average over r = a);
    asserted at 3 and 10."""
    exact = nm.linear_shell_shielding(1000.0, A, B)
    errs = []
    for n in (16, 32):
        s = ns.solve_shell(nm.LinearLaw(1000.0), A, B, nm.Background.uniform(1.0), n_theta=n, order=order)
        assert s.converged
        errs.append(abs(_cavity_B(s) - exact) / exact)
    assert errs[0] / errs[1] > min_rate, errs
    assert errs[1] < (6e-2 if order == 1 else 3e-5), errs
    # the exterior: the reaction's dipole against the mode solution
    ref = nm.linear_shell_multipole(1000.0, A, B, 1)["reaction"]
    assert s.reaction_ratio(1) == pytest.approx(ref, rel=2e-3 if order == 1 else 1e-5)


def test_linear_shell_gradient_background_order_two_mode():
    """A pure order-2 background (beta_2 = 0.5 T/m): the cavity's order-2 coefficient over the background's against
    the exact mode solution, and no order-1 response."""
    ex = nm.linear_shell_multipole(1000.0, A, B, 2)
    errs = []
    for n in (16, 32):
        s = ns.solve_shell(nm.LinearLaw(1000.0), A, B, nm.Background({2: 0.5}), n_theta=n)
        c = s.cavity_coefficients(4)
        errs.append(abs(c[2] / 0.5 - ex["transmission"]) / ex["transmission"])
        assert abs(c[1]) < 1e-9 * 0.5 and abs(c[3]) < 1e-9 * 0.5
    assert errs[0] / errs[1] > 10 and errs[1] < 1e-3, errs
    assert s.reaction_ratio(2) == pytest.approx(ex["reaction"], rel=1e-5)


@pytest.mark.parametrize("B0", [0.3, 1.0, 3.0])
def test_saturating_solid_sphere_against_the_ellipsoid_closed_form(B0):
    """The solid sphere (a = 0) of the knee law in a uniform field is uniformly magnetized; its dipole moment
    m = (4 pi / 3) b^3 M with M from mu0 (2/3) H(B) + B/3 = B0. Below the knee (0.3 T), at the knee's far side (1 T:
    B_in = 2.332 T) and deep in saturation (3 T)."""
    st = nm.ellipsoid_axial(KNEE, 1.0 / 3.0, B0)
    m_exact = 4.0 * math.pi / 3.0 * st["M_A_per_m"]
    errs = []
    for n in (16, 32):
        s = ns.solve_shell(KNEE, 0.0, 1.0, nm.Background.uniform(B0), n_theta=n, thresholds=(KNEE.B_sat,))
        assert s.converged and s.relative_residual < 1e-11
        errs.append(abs(s.dipole_moment_A_m2() - m_exact) / m_exact)
    assert errs[1] < 2e-6, errs
    assert errs[0] / errs[1] > 8, errs
    frac = s.material_stats[f"fraction_above_{KNEE.B_sat:g}_T"]
    assert frac == (0.0 if st["B_T"] < KNEE.B_sat else 1.0)
    if B0 > 0.7:
        assert s.newton_iterations >= 2   # the linear start is far from the saturated state


def test_solid_sphere_interior_field_is_uniform():
    """Deep in saturation the interior B is uniform (2.332 T at B0 = 1 T); the finite-element field inside, sampled
    away from the surface, agrees to the pointwise accuracy of grad phi (O(h^2) at order 2)."""
    s = ns.solve_shell(KNEE, 0.0, 1.0, nm.Background.uniform(1.0), n_theta=48)
    rho = np.array([0.0, 0.2, 0.3, 0.1, 0.5])
    z = np.array([0.3, 0.0, 0.3, -0.5, -0.2])
    Br, Bz = s.B_fe(rho, z)
    assert np.max(np.abs(Bz - 2.332)) < 2e-3 and np.max(np.abs(Br)) < 2e-3
    # outside: the dipole field of the closed form, from the exterior expansion
    for x, y in ((0.0, 2.0), (1.6, 0.3), (1.2, -1.4)):
        br, bz = s.B_exterior([x], [y])
        er, ez = nm.sphere_field(KNEE, 1.0, 1.0, [x], [y])
        assert float(bz[0]) == pytest.approx(float(ez[0]), rel=1e-6)
        assert float(br[0]) == pytest.approx(float(er[0]), abs=1e-6)


# ----------------------------------------------------------------------------------------- self-convergence
def _levels(law, bg, levels=(16, 32, 64), thr=2.0):
    return [ns.solve_shell(law, A, B, bg, n_theta=n, n_radial=ns._grid_for(A, n), thresholds=(thr,)) for n in levels]


@pytest.mark.parametrize("bg", [nm.Background.uniform(0.3), nm.Background.gradient(0.3, 0.6)],
                         ids=["uniform", "gradient"])
def test_saturating_knee_shell_converges_under_refinement(bg):
    """The knee-law shell (mu_r 1000, B_sat 2 T, a/b = 0.8) in 0.3 T, uniform and with a gradient of 0.6 T/m (which
    reverses the field at the bottom of the shell), saturates over about half of its volume: a non-uniform saturated
    state with a front inside the iron, across which dB/dH drops by a factor of 1000. The co-energy converges at a
    clear rate; the cavity field and the dipole moment converge irregularly at these coarse grids (the front crosses
    elements differently at each level; the record shows the finer levels) and are asserted to settle within 2e-3."""
    sols = _levels(KNEE, bg)
    for s in sols:
        assert s.converged and s.newton_iterations >= 3
        assert 0.3 < s.material_stats["fraction_above_2_T"] < 0.7
    pi = [s.coenergy_J for s in sols]
    assert abs(pi[2] - pi[1]) < abs(pi[1] - pi[0]) / 3, pi
    for f in (_cavity_B, lambda s: s.dipole_moment_A_m2()):
        v = [f(s) for s in sols]
        assert abs(v[2] - v[1]) < 2e-3 * abs(v[2]) and abs(v[2] - v[0]) < 5e-3 * abs(v[2]), v


def test_saturating_c1_table_shell_converges_regularly():
    """With a continuously differentiable law (a table whose last secant is the continuation slope 1/mu0) the
    saturated state converges at a clear rate in every output: successive differences fall by more than 3."""
    sols = _levels(ns.c1_table_law(), nm.Background.gradient(0.2, 0.4), thr=1.7)
    for s in sols:
        assert s.converged
        assert 0.2 < s.material_stats["fraction_above_1.7_T"] < 0.5
    for f in (_cavity_B, lambda s: s.cavity_coefficients(4)[2], lambda s: s.dipole_moment_A_m2(),
              lambda s: s.coenergy_J):
        v = [f(s) for s in sols]
        assert abs(v[2] - v[1]) < abs(v[1] - v[0]) / 3, v


def test_table_law_shell_converges():
    """The G0 table law (its dH/dB jumps at the last point): fields inside the table and beyond it."""
    sols = _levels(ns.legacy_table_law(), nm.Background.gradient(0.2, 0.4), levels=(16, 32), thr=1.7)
    for s in sols:
        assert s.converged and s.newton_iterations >= 2
        assert 0.2 < s.material_stats["fraction_above_1.7_T"] < 0.5
    assert _cavity_B(sols[1]) == pytest.approx(_cavity_B(sols[0]), rel=2e-3)


# ----------------------------------------------------------------------------------------- the method's parts
def test_exterior_radius_and_order_do_not_matter():
    bg = nm.Background.gradient(0.3, 0.6)
    base = ns.solve_shell(KNEE, A, B, bg, n_theta=32)
    coarse_vs_fine = abs(_cavity_B(base) - _cavity_B(ns.solve_shell(KNEE, A, B, bg, n_theta=16)))
    for kw in ({"outer": 1.25}, {"outer": 2.0}, {"dtn_order": 30}, {"dtn_order": 64}):
        s = ns.solve_shell(KNEE, A, B, bg, n_theta=32, **kw)
        assert abs(_cavity_B(s) - _cavity_B(base)) < 0.2 * coarse_vs_fine, kw
        assert s.dipole_moment_A_m2() == pytest.approx(base.dipole_moment_A_m2(), rel=1e-4)


def test_the_initial_guess_does_not_matter():
    s1 = ns.solve_shell(KNEE, A, B, nm.Background.uniform(0.3), n_theta=24, initial="linear")
    s2 = ns.solve_shell(KNEE, A, B, nm.Background.uniform(0.3), n_theta=24, initial="zero")
    assert np.max(np.abs(s1.phi - s2.phi)) < 1e-8 * np.max(np.abs(s1.phi))


def test_merit_function_is_the_potential_of_the_residual():
    """d Pi / d phi along a direction equals residual . direction (central difference), at a saturated state."""
    P = ns._Problem(KNEE, A, B, nm.Background.uniform(1.0), 12, 2, 1.5, None, None, None)
    rng = np.random.default_rng(3)
    phi = 2e5 * rng.standard_normal(P.g.ndof)
    v = rng.standard_normal(P.g.ndof)
    r, _, _ = P.residual(phi)
    h = 1.0
    fd = (P.residual(phi + h * v)[1] - P.residual(phi - h * v)[1]) / (2 * h)
    assert fd == pytest.approx(float(r @ v), rel=1e-6)
    # and the tangent is the residual's derivative
    K = P.tangent(phi)
    fd = (P.residual(phi + h * v)[0] - P.residual(phi - h * v)[0]) / (2 * h)
    assert np.linalg.norm(fd - K @ v) < 1e-5 * np.linalg.norm(K @ v)


def test_uniform_background_excites_odd_orders_only_and_linear_problems_superpose():
    s = ns.solve_shell(KNEE, A, B, nm.Background.uniform(1.0), n_theta=24)
    c = s.exterior_coefficients(6)
    assert np.max(np.abs(c[0::2])) < 1e-9 * abs(c[1])
    lin = nm.LinearLaw(300.0)
    s1 = ns.solve_shell(lin, A, B, nm.Background({1: 0.4}), n_theta=20)
    s2 = ns.solve_shell(lin, A, B, nm.Background({2: 0.7}), n_theta=20)
    s3 = ns.solve_shell(lin, A, B, nm.Background({1: 0.4, 2: 0.7}), n_theta=20)
    assert np.max(np.abs(s3.phi - s1.phi - s2.phi)) < 1e-10 * np.max(np.abs(s3.phi))


def test_multipole_outputs_agree_with_the_finite_element_field():
    """The two series the solver reports agree with the finite-element field where both are valid: the cavity
    series (its coefficients projected from the potential on r = a) inside the cavity, and the exterior series (from
    the potential on r = R) at r = R, on a saturated shell in a gradient background."""
    s = ns.solve_shell(KNEE, A, B, nm.Background.gradient(0.3, 0.6), n_theta=40)
    for r, th in ((0.3 * A, 0.4), (0.6 * A, 1.3), (0.85 * A, 2.6), (0.85 * A, 0.2)):
        x, y = [r * math.sin(th)], [r * math.cos(th)]
        cs, fe = s.B_cavity(x, y), s.B_fe(x, y)
        scale = max(math.hypot(float(cs[0][0]), float(cs[1][0])), 0.1)   # the cavity field is 0.03 to 0.35 T
        assert math.hypot(float(cs[0][0] - fe[0][0]), float(cs[1][0] - fe[1][0])) < 5e-3 * scale, (r, th)
    for th in (0.3, 1.1, 2.4):
        vals = [s.B_at([r * math.sin(th)], [r * math.cos(th)]) for r in (s.R * (1 - 1e-9), s.R * (1 + 1e-9))]
        for c in (0, 1):
            # the finite-element side is pointwise (O(h^2) at order 2: 3e-4 T at n = 40, 7e-5 T at n = 80)
            assert float(vals[0][c][0]) == pytest.approx(float(vals[1][c][0]), abs=1e-3), th
