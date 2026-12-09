"""The independent references of the general-background tests (tests/reference/background_sources_reference.py):
each route agrees with a second, different route, and the C++ unit test's reference values are what the generator
writes. Pure Python (numpy, scipy); passes without a build."""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "reference"))
sys.path.insert(0, str(ROOT / "tests"))
import background_sources_reference as ref  # noqa: E402

warnings.filterwarnings("ignore", module="scipy.integrate")


@pytest.fixture(scope="module")
def checks():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ref.self_checks(verbose=False)


def test_loop_routes_agree(checks):
    # paired quadrature against the near-axis series: the series' truncation (rho/a)^4 is 1e-12 at rho = 1e-3 a and
    # below round-off from 1e-4 a down (measured 1.3e-11 worst, at rho = 1e-3 a)
    assert checks["paired_vs_series_near_axis"] < 5e-11
    assert checks["axis_Bz"] < 1e-14
    assert checks["paired_vs_textbook_away"] < 1e-12
    # near the wire: the textbook form against the tan(p/2) route, within the conditioning 1e-16 a/delta (measured 0.44)
    assert checks["textbook_vs_tan_half_near_wire_over_conditioning"] < 3.0
    assert checks["cartesian_vs_meridional_B"] < 1e-13
    assert checks["cartesian_vs_meridional_A"] < 1e-12
    # the Cartesian gradient: against fourth-order differences (truncation ~1e-8 at h = 1e-3 m), traceless, symmetric
    assert checks["cartesian_gradient_vs_differences"] < 3e-8
    assert checks["gradient_trace"] < 1e-13 and checks["gradient_asymmetry"] < 1e-13
    assert checks["curl_A_vs_B"] < 3e-8


def test_loop_near_axis_series_at_tiny_radii():
    a = 0.5
    for rho in (1e-12, 1e-9, 1e-6):
        q = ref.loop_meridional(a, rho, 0.3)
        s = ref.loop_near_axis(a, rho, 0.3)
        for i in range(3):
            assert abs(q[i] - s[i]) <= 1e-14 * abs(s[i]), (rho, i, q, s)


def test_scalar_potential(checks):
    # -mu0 grad chi = B by central differences of the quadrature (h = 1e-5 m: round-off ~1e-9, measured 1.3e-8)
    assert checks["minus_mu0_grad_chi_vs_B"] < 1e-7
    assert checks["axis_solid_angle"] < 1e-13
    assert checks["paxton_vs_quadrature_chi_disc"] < 1e-13
    a, I = 0.4, 3.0
    # branch 0 jumps by I across the plane outside the loop, branch 1 across the disc; far away 0 tends to -+I/2
    up, dn = ref.loop_chi(a, 2 * a, 1e-9, I, 0), ref.loop_chi(a, 2 * a, -1e-9, I, 0)
    assert abs((dn - up) - I) < 1e-7 * I
    up, dn = ref.loop_chi(a, 0.5 * a, 1e-9, I, 1), ref.loop_chi(a, 0.5 * a, -1e-9, I, 1)
    assert abs((up - dn) - I) < 1e-7 * I
    assert abs(ref.loop_chi(a, 0.0, 1e4 * a, I, 0) + I / 2) < 1e-7 * I
    assert abs(ref.loop_chi(a, 0.0, 1e4 * a, I, 1)) < 1e-7 * I


def test_dipole(checks):
    # the loop at 100 radii: the dipole to O((a/r)^2) (measured 1.0e-4 at a/r = 0.01)
    assert checks["loop_at_100a_vs_dipole_B"] < 3e-4
    assert checks["dipole_gradient_vs_differences"] < 1e-9
    assert checks["dipole_minus_mu0_grad_chi_vs_B"] < 1e-9


def test_tricubic_interpolant(checks):
    # five-point slopes reproduce a cubic per variable (design 3.5: 2.7e-15), on a non-uniform grid too
    assert checks["cubic_reproduced"] < 1e-13
    # rate 3 of curl(I A) on uniform grids (design 3.5: 1.9e-5, 2.2e-6, 2.7e-7; measured 2.3e-5, 1.8e-6, 2.3e-7)
    e = checks["gridA_B_errors_h8_h16_h32"]
    assert 2.7 <= checks["gridA_rates"][1] <= 3.3, checks["gridA_rates"]
    assert e[2] < 5e-7
    assert checks["gridA_divB_over_gradB"] < 1e-12


def test_interpolant_with_three_point_slopes_has_rate_two():
    """The planted defect "three-point slopes" is visible to the rate and the cubic (design 3.5): a check of the
    reference's discriminating power, with the slopes replaced in a copy."""
    src = ref.Loop([0.6, 2.2, -0.4], [0.3, 1.0, 0.2], 1.5, 1.0e4)
    rng = np.random.default_rng(1)
    Q = rng.uniform(-0.5, 0.5, size=(100, 3))
    Bex = src.field_textbook(Q)[0]
    errs = []
    for n in (16, 32):
        xs = np.arange(-n // 2 - 4, n // 2 + 5) / n
        g = ref.GridA.sample(lambda P: src.field_textbook(P)[1], xs, xs, xs)
        for h in (g.hx, g.hy, g.hz):   # three-point (centred, one-sided at the ends) slopes
            S = np.zeros_like(h.S)
            x = h.x
            for i in range(len(x)):
                lo = min(max(i - 1, 0), len(x) - 3)
                sub = ref.lagrange_slope_matrix(x[lo:lo + 3])
                S[i, lo:lo + 3] = sub[i - lo]
            h.S = S
        errs.append(np.max(np.linalg.norm(g.eval(Q)[1] - Bex, axis=1)) / np.max(np.linalg.norm(Bex, axis=1)))
    assert abs(math.log2(errs[0] / errs[1]) - 2.0) < 0.3, errs


def test_exterior_term_references(checks):
    # a finite pickup loop and a tilted source at 2.3 R1: E/total = 1.209, series = direct to 5e-12 at L = 12
    assert checks["finite_pickup_E_over_total"] == pytest.approx(1.2088, abs=2e-4)
    assert checks["series_L12_vs_direct_over_total"] < 1e-10
    # uniform field with the magnet's axis off the centre: total in closed form; E is one third of mu0 m . A(c), at
    # l = 1 only
    assert checks["uniform_total_vs_closed_form"] < 1e-13
    assert checks["uniform_E_direct_vs_one_third"] < 1e-12
    assert checks["uniform_series_l1_vs_one_third"] < 1e-12
    assert checks["uniform_series_l2_to_l4_over_E"] < 1e-12


def test_case_references_meet_the_strength_rule():
    """The designs of the 3D tests are strong enough: the exterior term is at least 5 % of Psi in the
    filamentary model, and for T6 at the smallest radius the degrees >= 2 carry at least 5 % of Psi."""
    import _general_background_cases as C
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t7 = C.t7_uniform_reference()
        assert t7["fraction"] == pytest.approx(1 / 3, rel=1e-12)
        t6 = C.t6_filament_reference()
        r0 = t6["radii"][C.R1_T10[0]]
        assert abs(r0["fraction"]) >= 0.3 and abs(r0["l_ge_2_over_total"]) >= 0.1, r0
        for R, r in t6["radii"].items():
            assert r["wire_gap_over_R1"] >= 0.1, (R, r)   # design 5.4: every wire at least 0.1 R1 from S
        # the exterior term at the two radii with the source outside is the same, and differs with it inside
        rr = [t6["radii"][R]["E"] for R in C.R1_T10]
        assert rr[0] == pytest.approx(rr[1], rel=1e-9) and abs(rr[2] - rr[0]) > 0.5 * abs(rr[0])
        t13 = C.t13_parts()
        assert t13["fraction"] >= 0.3 and t13["without_exterior"] <= 0.7


def test_cpp_reference_file_is_the_generator_output():
    """cpp/tests/data/background_sources_reference.json is what the generator writes (never hand-edited)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fresh = json.loads(json.dumps(ref.cpp_reference_values()))
    stored = json.loads(ref.CPP_DATA.read_text())

    # The floor of each value is 1e-12 of its key's scale within its top-level section, taken over the points at least
    # 0.05 radii from a wire: a value that is analytically zero (A on a tilted loop's axis) comes out as 0 or as
    # round-off of 1e-19 T m depending on the BLAS kernel (OPENBLAS_CORETYPE=HASWELL, which the gate's G0 runs set,
    # gives 1e-19; the stored file has 0). The scale is per section, and excludes the near-wire points (12 500 T), so that
    # the far loop's and the dipole's small values are compared (a scale over the whole file hid them: a floor up to
    # 800 times the value). Near a wire a point's values carry the conditioning of a - rho, 1e-15 a / delta in the
    # default frame and ten times that in the tilted one (its point is rebuilt through a rotation): measured, the two
    # kernels give B at delta = 1e-6 a of the tilted loop 6e-11 apart, and chi there (about 0 against I/2) by 4e-12 I.
    scale: dict = {}

    def scan(a, sec, key="", radius=None, skip=False):
        if isinstance(a, dict):
            radius = a.get("radius", radius)
            if "wire_distance" in a and radius and a["wire_distance"] < 0.05 * radius:
                skip = True
            for k, v in a.items():
                scan(v, sec, k, radius, skip)
        elif isinstance(a, list):
            for v in a:
                scan(v, sec, key, radius, skip)
        elif isinstance(a, float) and not skip:
            scale[(sec, key)] = max(scale.get((sec, key), 0.0), abs(a))

    for sec, v in fresh.items():
        scan(v, sec)

    def close(a, b, sec, path="", key="", rel=1e-12, radius=None):
        if isinstance(a, dict):
            assert set(a) == set(b), path
            radius = a.get("radius", radius)
            if "wire_distance" in a and radius:
                rel = max(rel, 1e-14 * radius / a["wire_distance"])
            for k in a:
                close(a[k], b[k], sec, f"{path}/{k}", k, rel, radius)
        elif isinstance(a, list):
            assert len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b)):
                close(x, y, sec, f"{path}/{i}", key, rel, radius)
        elif isinstance(a, float):
            # quadrature results may differ in the last digits across scipy builds
            assert b == pytest.approx(a, rel=rel, abs=rel * scale.get((sec, key), 0.0) + 1e-300), path
        else:
            assert a == b, path

    assert set(fresh) == set(stored)
    for sec in fresh:
        close(fresh[sec], stored[sec], sec, "/" + sec)



def test_sphere_multipole_reference(checks):
    """T4's reference: a sphere (mu_r, or a superconductor) in the field of an axial dipole or a coaxial loop, degree
    by degree; mu_r = 1 gives back the applied field, B_n and H_t are continuous at the surface, and a uniform field
    gives 3 mu_r/(mu_r + 2) inside."""
    assert checks["sphere_mu1_vs_dipole"] < 1e-13
    assert checks["sphere_mu1_vs_loop"] < 1e-12
    assert checks["sphere_continuity"] < 1e-7          # points at R (1 -+ 1e-9)
    assert checks["sphere_uniform_interior_3mu_over_mu_plus_2"] < 1e-14


def test_force_of_a_coaxial_loop_on_a_sphere(checks):
    """The force of a coaxial loop on a sphere (mu_r 10 or a superconductor), the Lorentz force of the reaction field on
    the wire, against the four-point derivative of the interaction potential's closed form (step 1e-4 m): agree to the
    difference's truncation (measured 1.2e-10; 1.0e-8 at a step three times longer, the h^4 rate)."""
    assert checks["coaxial_loop_force_vs_dPi_c"] < 1e-9
