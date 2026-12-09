"""Self-checks of the references of the energy, interaction-potential and force tests
(benchmarks/force_energy_reference.py and its record). No engine code is involved: each closed form is checked against
a second, independent evaluation (a derivative identity, a quadrature, the dual scalar-potential solver of
benchmarks/nonlinear_shell_solver.py, or a limit), and the record is checked to be what the module writes."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import force_energy_reference as fer
import nonlinear_magnetic_reference as nmr

MU0 = nmr.MU0
KNEE = nmr.KneeLaw(1000.0, 2.0)
A = 0.1
V = 4 * math.pi * A ** 3 / 3


def test_record_is_what_the_module_writes():
    """The committed record equals a fresh evaluation (its numbers are generated, never edited by hand)."""
    rec = json.loads(fer.RECORD.read_text("utf-8"))
    fresh = json.loads(json.dumps(fer.record()))

    # An error estimate (the difference of the quantity on two grids, key "<q>_error_<unit>") is compared to 1e-9 of
    # the quantity it estimates the error of: as a difference of two nearly equal numbers its own relative round-off
    # is large (measured on lr8, OMP_NUM_THREADS 2: 1.0e-9 of interaction_potential_error_J = 3.6e-3 J, i.e. 8e-16 of
    # interaction_potential_J = -4436 J).
    def close(a, b, path="", scale=0.0):
        if isinstance(a, dict):
            assert set(a) == set(b), path
            for k in a:
                base = k.replace("_error_", "_") if "_error_" in k else None
                sc = abs(a[base]) if base in a and isinstance(a[base], float) else 0.0
                close(a[k], b[k], path + "/" + k, sc)
        elif isinstance(a, list):
            assert len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b)):
                close(x, y, f"{path}[{i}]")
        elif isinstance(a, float):
            assert a == pytest.approx(b, rel=1e-9, abs=max(1e-12, 1e-9 * scale)), path
        else:
            assert a == b, path

    close(rec, fresh)


@pytest.mark.parametrize("B0", [0.1, 0.3, 0.6, 0.668, 0.7, 1.0, 3.0])
def test_interaction_potential_derivative_is_minus_the_moment(B0):
    """Envelope theorem: dPi_c/dB0 = -m (central difference of the closed form against the ellipsoid's moment)."""
    h = 1e-5
    onset = fer.ellipsoid_onset_B0(KNEE, 1 / 3)
    if abs(B0 - onset) < 2 * h:
        pytest.skip("the moment has a kink at the knee")
    d = (fer.ellipsoid_interaction_potential(KNEE, 1 / 3, B0 + h, V) -
         fer.ellipsoid_interaction_potential(KNEE, 1 / 3, B0 - h, V)) / (2 * h)
    m = V * fer.ellipsoid_magnetization(KNEE, 1 / 3, B0)
    assert d == pytest.approx(-m, rel=1e-8)


def test_linear_limit_of_the_interaction_potential():
    """Linear body: Pi_c = -(1/2) int M . B_bg, for the knee law below the knee and the linear closed form."""
    for B0 in (0.1, 0.3, 0.6):
        M = fer.ellipsoid_magnetization(KNEE, 1 / 3, B0)
        assert fer.ellipsoid_interaction_potential(KNEE, 1 / 3, B0, V) == pytest.approx(-0.5 * V * M * B0, rel=1e-10)
        lin = fer.linear_sphere_harmonic(1000.0, A, {1: B0})
        assert lin["interaction_potential_J"] == pytest.approx(-0.5 * V * M * B0, rel=1e-10)


def test_superconducting_sphere_is_the_zero_permeability_limit():
    """mu_r -> 0: the linear formulas give the superconducting sphere; its force is the classical
    F = -(2 pi a^3 / mu0) B0 G, and the force potential must include the body's elements: without them the
    derivative misses (V / mu0) B0 G."""
    B0, G = 0.7, 0.5
    sc = fer.linear_sphere_harmonic(0.0, A, {1: B0, 2: G / 2})
    near = fer.linear_sphere_harmonic(1e-9, A, {1: B0, 2: G / 2})
    assert sc["interaction_potential_J"] == pytest.approx(near["interaction_potential_J"], rel=1e-8)
    assert sc["Fz_N"] == pytest.approx(-2 * math.pi * A ** 3 * B0 * G / MU0, rel=1e-12)
    h = 1e-6
    Pi = lambda b: fer.linear_sphere_harmonic(0.0, A, {1: b, 2: G / 2})
    d_with = (Pi(B0 + h)["interaction_potential_J"] - Pi(B0 - h)["interaction_potential_J"]) / (2 * h)
    d_without = (Pi(B0 + h)["interaction_potential_without_body_J"] -
                 Pi(B0 - h)["interaction_potential_without_body_J"]) / (2 * h)
    assert -G * d_with == pytest.approx(sc["Fz_N"], rel=1e-7)
    assert -G * d_without == pytest.approx(sc["Fz_N"] + V * B0 * G / MU0, rel=1e-7)
    assert sc["superconductor_part_J"] == pytest.approx((V / (2 * MU0)) * (B0 ** 2 + 0.3 * G ** 2 * A ** 2), rel=1e-12)


def test_exterior_part_of_a_dipole():
    """The exterior energy of the linear sphere's reaction beyond R equals mu0 m^2 / (12 pi R^3)."""
    for mu in (10.0, 0.0):
        for R in (0.25, 0.5):
            r = fer.linear_sphere_harmonic(mu, A, {1: 1.0}, exterior_radius=R)
            assert r["exterior_part_J"] == pytest.approx(fer.dipole_exterior_energy(r["moment_A_m2"], R), rel=1e-12)


@pytest.mark.parametrize("mu_r", [10.0, 1000.0])
def test_dual_solver_reproduces_the_closed_forms(mu_r):
    """The dual (scalar-potential) evaluation of Pi_c and m against the exact linear-sphere formula in a gradient,
    and against -V int M db for the knee sphere in a uniform field."""
    bg = nmr.Background.gradient(1.0, 0.5)
    r = fer.nonlinear_sphere_harmonic(nmr.LinearLaw(mu_r), A, bg)
    ex = fer.linear_sphere_harmonic(mu_r, A, {1: 1.0, 2: 0.25})
    assert r["interaction_potential_J"] == pytest.approx(ex["interaction_potential_J"], rel=2e-6)
    assert r["moment_A_m2"] == pytest.approx(ex["moment_A_m2"], rel=2e-6)
    for B0 in (0.3, 1.0, 3.0):
        k = fer.nonlinear_sphere_harmonic(KNEE, A, nmr.Background.uniform(B0))
        assert k["interaction_potential_J"] == pytest.approx(
            fer.ellipsoid_interaction_potential(KNEE, 1 / 3, B0, V), rel=2e-6)


def test_record_nonlinear_references_are_converged():
    """The dual solver's two grids agree to 1e-4 of Pi_c and of m (the engines' tolerances are far wider)."""
    rec = json.loads(fer.RECORD.read_text("utf-8"))
    for r in rec["nonlinear_sphere_gradient"]:
        assert r["interaction_potential_error_J"] < 1e-4 * abs(r["interaction_potential_J"]), r
        assert r["moment_error_A_m2"] < 1e-4 * abs(r["moment_A_m2"]), r
        assert r["Fz_N"] == pytest.approx(r["G_T_per_m"] * r["moment_A_m2"], rel=1e-14)


@pytest.mark.parametrize("B0", [0.3, 1.0, 3.0])
def test_split_sphere_forces(B0):
    """Closed forms of the gap-opening forces against quadrature of the traction over one half's closed surface;
    the two halves' forces are -pi a^2 mu0 M^2 / 4 (cut across) and +pi a^2 mu0 M^2 / 8 (cut along)."""
    M = fer.ellipsoid_magnetization(KNEE, 1 / 3, B0)
    f = fer.split_sphere_forces(B0, M, A)
    q = fer.split_sphere_forces_quadrature(B0, M, A)
    assert f["across_field"]["Fz_upper_half_N"] == pytest.approx(f["across_field"]["closed_form_N"], rel=1e-12)
    assert f["along_field"]["Fx_half_x_positive_N"] == pytest.approx(f["along_field"]["closed_form_N"], rel=1e-12)
    assert q["across_field_Fz_N"] == pytest.approx(f["across_field"]["closed_form_N"], rel=1e-10)
    assert q["along_field_Fx_N"] == pytest.approx(f["along_field"]["closed_form_N"], rel=1e-10)


def test_split_sphere_material_side_tractions_differ():
    """The plants of the contact traction change the split sphere's force by far more than the contact tolerance:
    (a) the material's stress H B^T - (H . B / 2) I on the contact face (a mesh velocity decaying in the neighbour)
    divides the across-field contact part by the secant mu_r; (b) the vacuum formula with the material's own B_t
    (B_in, along the flat face of the along-field cut) in place of mu0 H_t."""
    for B0 in (0.3, 1.0, 3.0):
        r = nmr.ellipsoid_axial(KNEE, 1 / 3, B0)
        mu_sec = r["B_T"] / (MU0 * r["H_A_per_m"])
        f = fer.split_sphere_forces(B0, r["M_A_per_m"], A)
        across, along = f["across_field"], f["along_field"]
        assert along["contact_face_N"] == pytest.approx(math.pi * A * A * f["q_T"] ** 2 / (2 * MU0), rel=1e-12)
        wrong_a = across["curved_face_N"] + across["contact_face_N"] / mu_sec
        assert abs(wrong_a - across["closed_form_N"]) > 0.5 * abs(across["closed_form_N"])
        wrong_b = along["curved_face_N"] + math.pi * A * A * f["p_T"] ** 2 / (2 * MU0)
        assert abs(wrong_b - along["closed_form_N"]) > 0.5 * abs(along["closed_form_N"])


@pytest.mark.parametrize("B0", [0.3, 1.0, 3.0])
def test_cone_split_reduces_to_the_half_sphere_and_discriminates(B0):
    """The cone cut at beta = pi/2 is the half sphere; at 45 degrees the material-side B_t changes the force by far
    more than the contact tolerance (the axisymmetric case of a contact with tangential H)."""
    M = fer.ellipsoid_magnetization(KNEE, 1 / 3, B0)
    half = fer.cone_split_force(B0, M, A, math.pi / 2)
    assert half["Fz_polar_piece_N"] == pytest.approx(fer.split_sphere_forces(B0, M, A)["across_field"]["closed_form_N"],
                                                     rel=1e-10)
    c = fer.cone_split_force(B0, M, A, math.pi / 4)
    assert abs(c["material_side_N"] - c["Fz_polar_piece_N"]) > 0.3 * abs(c["Fz_polar_piece_N"])


def test_mean_stress_closed_form_and_uniform_pressure():
    """The sphere's mean stress in closed form against quadrature; and Hill's theorem on a uniform pressure P
    (Lame: u_r = -P (1 - 2 nu) r / E, so eps_bar = -P (1 - 2 nu) / E in every direction)."""
    for B0 in (0.3, 1.0):
        M = fer.ellipsoid_magnetization(KNEE, 1 / 3, B0)
        p, q = fer.sphere_surface_field(B0, M)
        a, b = fer.sphere_mean_stress(p, q), fer.sphere_mean_stress_quadrature(p, q)
        assert a["zz"] == pytest.approx(b["zz"], rel=1e-12)
        assert a["xx"] == pytest.approx(b["xx"], rel=1e-12)
    P, E, nu = 1e6, 200e9, 0.29
    e = fer.mean_strain({"zz": -P, "xx": -P}, E, nu)
    assert e["zz"] == pytest.approx(-P * (1 - 2 * nu) / E, rel=1e-14)
    assert e["xx"] == pytest.approx(-P * (1 - 2 * nu) / E, rel=1e-14)


def test_toroid_energy_coenergy():
    """Ring core in H = NI/(2 pi r): W + W' = NI Phi (Phi the core flux); linear regime W = W'; dW'/dNI = Phi."""
    for NI in (500.0, 1200.0, 5.0e4):
        r = fer.toroid_energy_coenergy(KNEE, NI, 0.1, 0.15, 0.05)
        assert r["energy_J"] + r["coenergy_J"] == pytest.approx(NI * r["core_flux_Wb"], rel=1e-10)
    lo = fer.toroid_energy_coenergy(KNEE, 500.0, 0.1, 0.15, 0.05)
    assert lo["energy_J"] == pytest.approx(lo["coenergy_J"], rel=1e-12)
    NI, h = 1200.0, 1e-3
    d = (fer.toroid_energy_coenergy(KNEE, NI + h, 0.1, 0.15, 0.05)["coenergy_J"] -
         fer.toroid_energy_coenergy(KNEE, NI - h, 0.1, 0.15, 0.05)["coenergy_J"]) / (2 * h)
    assert d == pytest.approx(fer.toroid_energy_coenergy(KNEE, NI, 0.1, 0.15, 0.05)["core_flux_Wb"], rel=1e-6)


def test_winding_moment_and_gap_fit():
    """m of a uniform-current rectangle against quadrature; the gap fit recovers a synthetic F0 and g_c."""
    r0, r1, NI = 0.10, 0.12, 1.0e4
    x, w = np.polynomial.legendre.leggauss(16)
    r = 0.5 * (r1 - r0) * (x + 1) + r0
    m = float(np.sum(0.5 * w * math.pi * r ** 2)) * NI
    assert fer.winding_moment((r0, r1), NI) == pytest.approx(m, rel=1e-13)
    g = np.array([0.00025, 0.0005, 0.001, 0.002])
    F = -1234.0 / (1 + g / 0.0042) ** 2
    fit = fer.gap_fit(g, F)
    assert fit["F0_N"] == pytest.approx(-1234.0, rel=1e-9)
    assert fit["g_c_m"] == pytest.approx(0.0042, rel=1e-8)


def test_cases_file_is_generated():
    """tests/data/forces_energy/cases.json is what make_cases.py writes (cases are generated, never hand-edited)."""
    import importlib.util

    path = ROOT / "tests" / "data" / "forces_energy"
    spec = importlib.util.spec_from_file_location("forces_energy_make_cases_check", path / "make_cases.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert json.loads((path / "cases.json").read_text("utf-8")) == json.loads(json.dumps(mod.cases()))


@pytest.mark.parametrize("B0", [0.3, 1.0, 3.0])
def test_interior_stress_limits_and_forms(B0):
    """tau of the uniformly magnetized sphere: the two forms differ by the isotropic pressure mu0 int_0^H M dH'; both
    tend to the vacuum Maxwell stress as M -> 0 (the mean elastic strain of a weak sphere vanishes as chi^2, while
    the surface traction alone leaves the free-space stress); in saturation the dipole form's strain no longer
    depends on the applied field (pole model: (mu0 / 2) M_n^2)."""
    E, nu = 200e9, 0.29
    d = fer.sphere_mean_strain_with_interior_stress(KNEE, B0, E, nu, "dipole")
    m = fer.sphere_mean_strain_with_interior_stress(KNEE, B0, E, nu, "minkowski")
    st = nmr.ellipsoid_axial(KNEE, 1 / 3, B0)
    H = st["H_A_per_m"]
    hs = np.linspace(0.0, H, 4001)
    Ms = np.asarray(KNEE.B_of_H(hs)) / MU0 - hs
    press = MU0 * float(np.trapezoid(Ms, hs))
    assert m["tau_Pa"]["zz"] - d["tau_Pa"]["zz"] == pytest.approx(-press, rel=1e-5)
    assert m["tau_Pa"]["xx"] - d["tau_Pa"]["xx"] == pytest.approx(-press, rel=1e-5)
    for chi in (1e-3, 1e-4):
        w = fer.sphere_mean_strain_with_interior_stress(nmr.LinearLaw(1 + chi), 1.0, E, nu, "dipole")
        assert abs(w["mean_strain"]["zz"]) < 2 * chi ** 2 / (2 * MU0 * E)
        assert abs(w["mean_strain_surface_only"]["zz"]) > 0.5 / (2 * MU0 * E)
    if B0 >= 1.0:  # saturated: M = M_s, the dipole form's strain is that of the pole model
        sat = fer.sphere_mean_strain_with_interior_stress(KNEE, 1.0, E, nu, "dipole")
        assert d["mean_strain"]["zz"] == pytest.approx(sat["mean_strain"]["zz"], rel=1e-9)
