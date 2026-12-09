"""The closed-form references for nonlinear magnetic materials (benchmarks/nonlinear_magnetic_reference.py).

Pure Python (numpy, scipy), seconds. Each closed form is checked against an independent route to the same number:
a second formula, a limit, a finite difference, or numbers computed beforehand by another route and printed to six
decimals."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import nonlinear_magnetic_reference as nm  # noqa: E402

MU0 = 4e-7 * math.pi
TABLE_B = [0.3, 0.8, 1.2, 1.45, 1.6, 1.7]
TABLE_H = [60.0, 150.0, 400.0, 1500.0, 6000.0, 20000.0]


def _laws():
    return [nm.LinearLaw(250.0), nm.KneeLaw(1000.0, 2.0), nm.KneeLaw(50.0, 0.7), nm.TableLaw(TABLE_B, TABLE_H)]


def _away_from_kinks(law, B, h):
    """Points farther than 3 h from every point where the law's derivative may jump."""
    kinks = []
    if isinstance(law, nm.KneeLaw):
        kinks = [law.B_sat]
    if isinstance(law, nm.TableLaw):
        kinks = list(law.Bn)
    keep = np.ones_like(B, dtype=bool)
    for k in kinks:
        keep &= np.abs(B - k) > 3 * h
    return B[keep]


# ----------------------------------------------------------------------------------------------- laws
@pytest.mark.parametrize("law", _laws(), ids=lambda l: l.name)
def test_law_derivatives_and_energy_are_consistent(law):
    """dH/dB is the derivative of H, and H the derivative of the energy density (central differences away from
    the kinks); the co-energy's derivative is B."""
    h = 1e-6
    B = _away_from_kinks(law, np.linspace(0.01, 3.0, 3001), h)
    fd = (law.H(B + h) - law.H(B - h)) / (2 * h)
    assert np.max(np.abs(fd / law.dHdB(B) - 1)) < 1e-7
    fd = (law.w(B + h) - law.w(B - h)) / (2 * h)
    assert np.max(np.abs(fd - law.H(B)) / law.H(B)) < 1e-7
    H = law.H(B)
    dH = 1e-6 * H
    fd = (law.coenergy(H + dH) - law.coenergy(H - dH)) / (2 * dH)
    assert np.max(np.abs(fd / law.B_of_H(H) - 1)) < 1e-6


@pytest.mark.parametrize("law", _laws(), ids=lambda l: l.name)
def test_law_inverse_round_trips_to_round_off(law):
    B = np.concatenate([[0.0], np.geomspace(1e-6, 10.0, 400)])
    H = law.H(B)
    assert np.all(np.diff(H) > 0)
    assert np.max(np.abs(law.B_of_H(H) - B) / np.maximum(B, 1e-300)) < 1e-13
    # the generic inversion of the base class agrees with each closed-form or per-segment inverse
    Hs = np.geomspace(1e-3, 1e7, 300)
    assert np.max(np.abs(nm.Law.B_of_H(law, Hs) / law.B_of_H(Hs) - 1)) < 1e-13
    assert np.max(np.abs(law.dBdH(Hs) * law.dHdB(law.B_of_H(Hs)) - 1)) < 1e-14


def test_knee_law_closed_forms():
    k = nm.KneeLaw(1000.0, 2.0)
    Hs = 2.0 / (MU0 * 1000.0)
    assert k.H_sat == pytest.approx(Hs, rel=1e-15)
    assert float(k.H(2.0)) == pytest.approx(Hs, rel=1e-15)
    assert float(k.H(3.0)) == pytest.approx(Hs + 1.0 / MU0, rel=1e-15)
    assert float(k.dHdB(1.999)) == pytest.approx(1 / (MU0 * 1000), rel=1e-15)
    assert float(k.dHdB(2.001)) == pytest.approx(1 / MU0, rel=1e-15)
    # energy below the knee, and the area under H(B) above it
    assert float(k.w(1.0)) == pytest.approx(0.5 / (MU0 * 1000), rel=1e-15)
    assert float(k.w(3.0)) == pytest.approx(0.5 * 2.0 * Hs + Hs * 1.0 + 0.5 / MU0, rel=1e-15)
    # Legendre duality at a point above the knee
    H = 1e5
    assert float(k.coenergy(H)) == pytest.approx(H * float(k.B_of_H(H)) - float(k.w(k.B_of_H(H))), rel=1e-14)


def test_table_law_interpolates_its_nodes_and_continues_with_vacuum_slope():
    t = nm.TableLaw(TABLE_B, TABLE_H)
    assert t.Bn[0] == 0 and t.Hn[0] == 0  # the origin is put in front
    assert np.allclose(t.H(np.array(TABLE_B)), TABLE_H, rtol=1e-15, atol=0)
    assert float(t.H(2.7)) == pytest.approx(TABLE_H[-1] + 1.0 / MU0, rel=1e-14)
    assert float(t.dHdB(1.9)) == pytest.approx(1 / MU0, rel=1e-15)
    # the interpolant is monotone and C1 at every interior node (Fritsch-Carlson)
    B = np.linspace(0, 1.7, 100001)
    assert np.all(np.diff(t.H(B)) > 0)
    for Bk in t.Bn[1:-1]:
        assert float(t.dHdB(Bk * (1 - 1e-13))) == pytest.approx(float(t.dHdB(Bk * (1 + 1e-13))), rel=1e-6)
    # the energy is the exact integral of the cubic pieces: compare with a fine Gauss-Legendre quadrature
    x, w = np.polynomial.legendre.leggauss(8)
    total = 0.0
    for lo, hi in zip(t.Bn[:-1], t.Bn[1:]):
        total += 0.5 * (hi - lo) * float(np.sum(w * t.H(0.5 * (hi - lo) * x + 0.5 * (hi + lo))))
    assert float(t.w(1.7)) == pytest.approx(total, rel=1e-14)


def test_table_law_slopes_follow_fritsch_carlson():
    """Node slopes by hand for a table whose limiter acts: secants 1, 10, 0.5 (in H per B)."""
    t = nm.TableLaw([1.0, 2.0, 3.0], [1.0, 11.0, 11.5])
    d = [1.0, 10.0, 0.5]
    m = [d[0], 0.5 * (d[0] + d[1]), 0.5 * (d[1] + d[2]), d[2]]
    # segment 0: alpha = 1, beta = 5.5, alpha^2 + beta^2 = 31.25 > 9: scaled by 3/sqrt(31.25)
    s = 3 / math.sqrt(1 + 5.5 ** 2)
    m[0], m[1] = s * 1.0 * d[0], s * 5.5 * d[0]
    # segment 1: alpha = m1/10, beta = 5.25/10: inside the circle
    # segment 2: alpha = 10.5, beta = 1: scaled
    a, b = m[2] / d[2], m[3] / d[2]
    if a * a + b * b > 9:
        s = 3 / math.sqrt(a * a + b * b)
        m[2], m[3] = s * a * d[2], s * b * d[2]
    assert np.allclose(t.m, m, rtol=1e-15, atol=0)


def test_law_from_material_reads_the_design_format():
    assert isinstance(nm.law_from_material({"kind": "iron"}), nm.KneeLaw)
    k = nm.law_from_material({"kind": "iron"})
    assert (k.mu_r, k.B_sat) == (1000.0, 2.0)  # the design format's defaults
    t = nm.law_from_material({"kind": "iron", "bh": "table", "B": TABLE_B, "H": TABLE_H})
    assert isinstance(t, nm.TableLaw) and len(t.Bn) == len(TABLE_B) + 1
    assert nm.law_from_material({"kind": "linear", "mu_r": 7}).mu_r == 7.0
    with pytest.raises(ValueError):
        nm.law_from_material({"kind": "iron", "bh": "spline"})
    # the kind soft_magnetic and its older name iron give the same law
    for mat in ({}, {"mu_r": 300.0, "B_sat": 1.6}, {"bh": "table", "B": TABLE_B, "H": TABLE_H}):
        a = nm.law_from_material({"kind": "soft_magnetic", **mat})
        b = nm.law_from_material({"kind": "iron", **mat})
        assert type(a) is type(b) and type(a) in (nm.KneeLaw, nm.TableLaw)
        assert vars(a).keys() == vars(b).keys()
        for k in vars(a):
            assert np.array_equal(np.asarray(vars(a)[k]), np.asarray(vars(b)[k])), k
    with pytest.raises(ValueError):
        nm.law_from_material({"kind": "Iron"})


# ----------------------------------------------------------------------------------------------- demagnetization
def test_demagnetizing_factors_of_a_sphere_and_their_sum():
    assert nm.demagnetizing_factors(1.0, 1.0, 1.0) == pytest.approx((1 / 3, 1 / 3, 1 / 3), rel=1e-14)
    rng = np.random.default_rng(1)
    for a, b, c in rng.uniform(0.1, 3.0, size=(20, 3)):
        N = nm.demagnetizing_factors(a, b, c)
        assert sum(N) == pytest.approx(1.0, rel=1e-13)
        # the longest axis has the smallest factor
        assert np.argmin(N) == np.argmax([a, b, c])


@pytest.mark.parametrize("m", [0.05, 0.3, 0.5, 0.999, 1.001, 2.0, 5.0, 40.0])
def test_spheroid_closed_forms_agree_with_carlson(m):
    Nz, Nx = nm.spheroid_demagnetizing_factors(m)
    Na, Nb, Nc = nm.demagnetizing_factors(1.0, 1.0, m)
    assert Nz == pytest.approx(Nc, rel=1e-11)
    assert Nx == pytest.approx(Na, rel=1e-11) and Na == pytest.approx(Nb, rel=1e-14)


def test_spheroid_limits():
    assert nm.spheroid_demagnetizing_factors(1.0) == pytest.approx((1 / 3, 1 / 3), rel=1e-15)
    assert nm.spheroid_demagnetizing_factors(1e4)[0] < 1e-6       # needle
    assert nm.spheroid_demagnetizing_factors(1e-4)[0] > 1 - 1e-3  # disk
    # long prolate spheroid: N_axis ~ (ln(2 m) - 1) / m^2
    m = 1e3
    assert nm.spheroid_demagnetizing_factors(m)[0] == pytest.approx((math.log(2 * m) - 1) / m ** 2, rel=1e-5)


# ----------------------------------------------------------------------------------------------- ellipsoids
def test_knee_sphere_matches_the_piecewise_closed_form():
    """N = 1/3: below the onset B = 3 B0 mu_r/(mu_r + 2); above it B = B0 + (2/3) B_sat (1 - 1/mu_r)."""
    k = nm.KneeLaw(1000.0, 2.0)
    onset = (2 * k.B_sat / k.mu_r + k.B_sat) / 3
    for B0 in np.concatenate([np.linspace(0.01, onset, 7), np.linspace(onset * 1.0001, 5.0, 9)]):
        B = nm.ellipsoid_axial(k, 1 / 3, B0)["B_T"]
        ref = 3 * B0 * k.mu_r / (k.mu_r + 2) if B0 <= onset else B0 + 2 / 3 * k.B_sat * (1 - 1 / k.mu_r)
        assert B == pytest.approx(ref, rel=2e-15)
    # symmetric in the sign of B0
    assert nm.ellipsoid_axial(k, 1 / 3, -0.7)["B_T"] == pytest.approx(-nm.ellipsoid_axial(k, 1 / 3, 0.7)["B_T"])


def test_closed_form_checks_are_reproduced():
    """Numbers computed beforehand by another route (knee mu_r = 1000, B_sat = 2 T), to six decimals."""
    r = nm.closed_form_checks()
    assert r["sphere_onset_B0_T"] == pytest.approx(0.668, abs=5e-7)
    got = [r["sphere_B_in_T"][k] for k in ("0.3", "0.668", "0.7", "1", "3")]
    assert got == pytest.approx([0.898204, 2.000000, 2.032000, 2.332000, 4.332000], abs=5e-7)
    assert r["spheroid_N_axis"] == pytest.approx(0.173564, abs=5e-7)
    assert r["spheroid_c_over_a_2_B0_1T_30deg_B_T"] == pytest.approx([0.917080, 2.409223], abs=5e-7)
    assert r["spheroid_relative_residual"] < 1e-14


@pytest.mark.parametrize("law", _laws(), ids=lambda l: l.name)
@pytest.mark.parametrize("N", [0.0, 0.1, 1 / 3, 0.8])
def test_ellipsoid_equation_is_satisfied(law, N):
    for B0 in (0.05, 0.5, 1.5, 4.0):
        st = nm.ellipsoid_axial(law, N, B0)
        assert MU0 * (1 - N) * st["H_A_per_m"] + N * st["B_T"] == pytest.approx(B0, rel=1e-14)
        assert st["M_A_per_m"] == pytest.approx(st["B_T"] / MU0 - st["H_A_per_m"], rel=1e-14)


def test_linear_ellipsoid_and_oblique_spheroid_closed_forms():
    lin = nm.LinearLaw(30.0)
    for N in (0.1, 1 / 3, 0.7):
        assert nm.ellipsoid_axial(lin, N, 0.4)["B_T"] == pytest.approx(0.4 / (N + (1 - N) / 30.0), rel=1e-14)
    Nz, Nx = nm.spheroid_demagnetizing_factors(0.5)
    st = nm.spheroid_oblique(lin, Nz, Nx, 0.4, math.radians(40))
    want = [0.4 * math.sin(math.radians(40)) / (Nx + (1 - Nx) / 30.0),
            0.4 * math.cos(math.radians(40)) / (Nz + (1 - Nz) / 30.0)]
    assert st["B_T"] == pytest.approx(want, rel=1e-13)


@pytest.mark.parametrize("law", _laws(), ids=lambda l: l.name)
def test_oblique_spheroid_reduces_to_the_axial_case_and_solves_its_equations(law):
    Nz, Nx = nm.spheroid_demagnetizing_factors(2.0)
    for B0 in (0.2, 1.0, 3.0):
        along = nm.spheroid_oblique(law, Nz, Nx, B0, 0.0)
        assert along["B_T"][1] == pytest.approx(nm.ellipsoid_axial(law, Nz, B0)["B_T"], rel=1e-13)
        assert abs(along["B_T"][0]) < 1e-14 * B0
        across = nm.spheroid_oblique(law, Nz, Nx, B0, math.pi / 2)
        assert across["B_T"][0] == pytest.approx(nm.ellipsoid_axial(law, Nx, B0)["B_T"], rel=1e-13)
        tilted = nm.spheroid_oblique(law, Nz, Nx, B0, math.radians(30))
        assert tilted["relative_residual"] < 1e-13
        # a prolate spheroid pulls the interior field towards its axis
        assert 0 < tilted["angle_from_axis_deg"] < 30


def test_sphere_field_outside_is_the_dipole_and_continuous_in_normal_b():
    k = nm.KneeLaw(1000.0, 2.0)
    a, B0 = 0.5, 1.0
    st = nm.ellipsoid_axial(k, 1 / 3, B0)
    # on the axis just outside the pole, B_z is continuous (normal component)
    Br, Bz = nm.sphere_field(k, a, B0, [0.0], [a * (1 + 1e-12)])
    assert Bz[0] == pytest.approx(st["B_T"], rel=1e-9)
    # at the equator outside, H_z is continuous (tangential): B_z = mu0 H_in
    Br, Bz = nm.sphere_field(k, a, B0, [a * (1 + 1e-12)], [0.0])
    assert Bz[0] == pytest.approx(MU0 * st["H_A_per_m"], rel=1e-9)
    # far away the background is recovered
    Br, Bz = nm.sphere_field(k, a, B0, [300.0], [400.0])
    assert Bz[0] == pytest.approx(B0, rel=1e-6)


# ----------------------------------------------------------------------------------------------- linear shells
@pytest.mark.parametrize("mu_r,a,b", [(10, 0.9, 1.0), (1000, 0.8, 1.0), (1000, 0.99, 1.0), (5e4, 0.5, 2.0)])
def test_linear_shell_closed_form_against_the_mode_equations(mu_r, a, b):
    assert nm.linear_shell_multipole(mu_r, a, b, 1)["transmission"] == pytest.approx(
        nm.linear_shell_shielding(mu_r, a, b), rel=1e-9)


def test_linear_shell_limits():
    assert nm.linear_shell_shielding(1.0, 0.5, 1.0) == pytest.approx(1.0, rel=1e-15)
    # a -> 0: a small spherical cavity in a solid sphere, whose interior B is 3 mu_r B0 / (mu_r + 2); the cavity
    # holds 3 / (2 mu_r + 1) of it (the cavity in a linear medium)
    mu = 40.0
    assert nm.linear_shell_shielding(mu, 0.0, 1.0) == pytest.approx(3 / (2 * mu + 1) * 3 * mu / (mu + 2), rel=1e-15)
    assert nm.linear_shell_multipole(mu, 1e-5, 1.0, 1)["transmission"] == pytest.approx(
        nm.linear_shell_shielding(mu, 0.0, 1.0), rel=1e-12)
    # a = 0 exactly: the solid sphere's interior coefficient, (2l+1)/(l mu_r + l + 1) for order l
    for l in (1, 2, 3, 5):
        assert nm.linear_shell_multipole(40.0, 0.0, 1.0, l)["transmission"] == pytest.approx(
            (2 * l + 1) / (l * 40.0 + l + 1), rel=1e-13)
        # a vanishingly thin shell transmits everything
        assert nm.linear_shell_multipole(40.0, 1 - 1e-9, 1.0, l)["transmission"] == pytest.approx(1.0, rel=1e-6)
        # mu_r = 1 is no shell at all
        r = nm.linear_shell_multipole(1.0, 0.5, 1.0, l)
        assert r["transmission"] == pytest.approx(1.0, rel=1e-14) and abs(r["reaction"]) < 1e-14


def test_linear_shell_mode_solution_satisfies_its_interface_conditions():
    mu_r, a, b, l = 300.0, 0.7, 1.0, 2
    r = nm.linear_shell_multipole(mu_r, a, b, l)
    A, C, D, E = r["transmission"], r["shell_C"], r["shell_D"], r["reaction"] * b ** (2 * l + 1)

    def psi(x):
        return A * x ** l if x < a else (C * x ** l + D * x ** (-l - 1) if x < b else x ** l + E * x ** (-l - 1))

    def flux(x):  # mu_r-weighted radial derivative (in units of mu0)
        if x < a:
            return l * A * x ** (l - 1)
        if x < b:
            return mu_r * (l * C * x ** (l - 1) - (l + 1) * D * x ** (-l - 2))
        return l * x ** (l - 1) - (l + 1) * E * x ** (-l - 2)

    for x in (a, b):
        e = 1e-12
        assert psi(x * (1 - e)) == pytest.approx(psi(x * (1 + e)), rel=1e-9)
        assert flux(x * (1 - e)) == pytest.approx(flux(x * (1 + e)), rel=1e-9)


# ----------------------------------------------------------------------------------------------- backgrounds
def test_background_is_divergence_and_curl_free_and_matches_its_definition():
    bg = nm.Background({1: 0.5, 2: 0.4, 3: 0.3})
    rho, z = 0.17, -0.23
    Br, Bz = bg.B(rho, z)
    assert float(Br) == pytest.approx(0.4 * -rho + 0.3 * (-3 * z * rho), rel=1e-14)
    assert float(Bz) == pytest.approx(0.5 + 0.4 * 2 * z + 0.3 * (3 * z * z - 1.5 * rho * rho), rel=1e-14)
    h = 1e-5
    div = ((rho + h) * bg.B(rho + h, z)[0] - (rho - h) * bg.B(rho - h, z)[0]) / (2 * h * rho) \
        + (bg.B(rho, z + h)[1] - bg.B(rho, z - h)[1]) / (2 * h)
    curl = (bg.B(rho, z + h)[0] - bg.B(rho, z - h)[0]) / (2 * h) - (bg.B(rho + h, z)[1] - bg.B(rho - h, z)[1]) / (2 * h)
    assert abs(div) < 1e-9 and abs(curl) < 1e-9
    # H = -grad psi
    r, th = math.hypot(rho, z), math.atan2(rho, z)
    Hr, Ht = bg.spherical(r, th)
    dpsi_dr = (bg.psi(r + h, th) - bg.psi(r - h, th)) / (2 * h)
    dpsi_dt = (bg.psi(r, th + h) - bg.psi(r, th - h)) / (2 * h) / r
    assert float(Hr) == pytest.approx(-float(dpsi_dr), rel=1e-8)
    assert float(Ht) == pytest.approx(-float(dpsi_dt), rel=1e-8)
    g = nm.Background.gradient(1.0, 0.8)
    assert float(g.B(0.0, 0.5)[1]) == pytest.approx(1.4, rel=1e-15)


def test_background_grid_is_in_the_design_format():
    bg = nm.Background.gradient(0.5, 0.8)
    r = [0.0, 0.1, 0.2]
    z = [-0.1, 0.0, 0.1, 0.2]
    gd = bg.grid(r, z)
    assert gd["type"] == "grid" and len(gd["Br"]) == len(gd["Bz_grid"]) == len(r) * len(z)
    iz, ir = 3, 2  # row-major, [iz * nr + ir]
    assert gd["Bz_grid"][iz * 3 + ir] == pytest.approx(0.5 + 0.8 * 0.2, rel=1e-14)
    assert gd["Br"][iz * 3 + ir] == pytest.approx(-0.4 * 0.2, rel=1e-14)
