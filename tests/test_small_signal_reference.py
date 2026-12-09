"""Self-checks of tests/reference/small_signal_reference.py (Python only, seconds): the tangent's structure, the
ellipsoid's incremental closed form against finite differences of its large-signal closed form, the ring-core
quadrature, the sleeve integral's limits and Rayleigh's identities (reversible mu_i, differential mu_i + 2 eta H,
loss (4/3) eta H_m^3 per cycle)."""
from __future__ import annotations

import math

import numpy as np
import pytest

import _small_signal_cases as C

ref = C.ref
MU0 = ref.MU0


def test_tangent_is_differential_along_and_secant_across():
    law = C.law_of(C.KNEE)
    for B in ([0.0, 0.0, 1.0], [0.3, -0.4, 2.2], [1e-3, 2e-3, -0.5]):
        B = np.array(B)
        K = ref.tangent(law, B)
        b = np.linalg.norm(B)
        e = B / b
        t = np.cross(e, [1.0, 0.0, 0.0] if abs(e[0]) < 0.9 else [0.0, 1.0, 0.0])
        t /= np.linalg.norm(t)
        assert e @ K @ e == pytest.approx(law.dHdB(b), rel=1e-14)
        assert t @ K @ t == pytest.approx(law.nu_secant(b), rel=1e-14)
        assert np.abs(K - K.T).max() == 0.0
        # the Newton form nu I + 2 dnu/dB^2 B B^T with dnu/dB^2 = (nu_d - nu_s) / (2 b^2)
        nu, dnu = law.nu_secant(b), (law.dHdB(b) - law.nu_secant(b)) / (2 * b * b)
        assert np.abs(K - (nu * np.eye(3) + 2 * dnu * np.outer(B, B))).max() <= 1e-12 * np.abs(K).max()


@pytest.mark.parametrize("material", ["knee", "table"])
@pytest.mark.parametrize("N,B0", [((1 / 3, 1 / 3, 1 / 3), (0.0, 0.0, 1.0)), ((1 / 3, 1 / 3, 1 / 3), (0.0, 0.0, 0.3)),
                                  ((0.2, 0.3, 0.5), (0.3, 0.5, 0.9))])
def test_ellipsoid_increment_is_the_derivative_of_the_large_signal_state(material, N, B0):
    """Finite differences of the large-signal closed form equal the incremental closed form with the tangent, to the
    differences' truncation (step 1e-6 T; measured 2.5e-11 and 4.4e-11 with the knee law)."""
    law = C.law_of(C.KNEE if material == "knee" else C.LEGACY_TABLE)
    Bin = ref.ellipsoid_state(law, N, B0)
    J = ref.ellipsoid_increment(law, N, Bin)
    J_fd = ref.ellipsoid_finite_difference(law, N, B0)
    assert np.abs(J - J_fd).max() <= 1e-7 * np.abs(J).max()


def test_sphere_along_and_across():
    """The sphere at B0 = 1 T with the knee law (B_in 2.332 T): along the bias the increment is 3/(2 + mu_d,r) = 1
    (mu_d,r = 1: invisible), across it 3 mu_s,r/(2 + mu_s,r) with mu_s,r = 2.332/0.334 = 6.982."""
    law = C.law_of(C.KNEE)
    Bin = ref.ellipsoid_state(law, (1 / 3,) * 3, (0.0, 0.0, 1.0))
    assert Bin[2] == pytest.approx(2.332, rel=1e-9)
    J = ref.ellipsoid_increment(law, (1 / 3,) * 3, Bin)
    mu_s = 2.332 / 0.334
    assert J[2, 2] == pytest.approx(1.0, rel=1e-8)
    assert J[0, 0] == pytest.approx(3 * mu_s / (2 + mu_s), rel=1e-8)


def test_ring_core_integral():
    law = C.law_of(C.LEGACY_TABLE)
    out = ref.ring_core_increment(law, 2 * math.pi * 0.1 * 400.0, 0.08, 0.12, 0.1)
    r = np.linspace(0.08, 0.12, 4001)
    for key, f in (("differential", law.mu_differential_of_H), ("secant", law.mu_secant_of_H)):
        v = np.array([f(40.0 / x) for x in r])
        from scipy.integrate import simpson
        assert out[key] == pytest.approx(0.1 / (2 * math.pi) * simpson((v - MU0) / r, x=r), rel=1e-9)
    assert out["secant"] > 2.5 * out["differential"]
    lin = C.law_of(C.linear(50.0))
    out = ref.ring_core_increment(lin, 1000.0, 0.08, 0.12, 0.1)
    assert out["differential"] == pytest.approx(0.1 / (2 * math.pi) * 49 * MU0 * math.log(1.5), rel=1e-12)


def test_sleeve_integral_of_a_constant_permeability():
    """Constant mu: int (mu - mu0) / (4 pi^2 rho^2) 2 pi (R + rho cos psi) rho drho dpsi = (mu - mu0) R ln(rho_i/rho_w)
    (the cos psi term integrates to zero)."""
    lin = C.law_of(C.linear(40.0))
    v = ref.sleeve_increment(lin, 0.1, 0.004, 0.012, I0=10.0)
    assert v == pytest.approx(39 * MU0 * 0.1 * math.log(3.0), rel=1e-9)
    v = ref.sleeve_increment(lin, 0.1, 0.004, 0.012, NI=10.0)
    assert v == pytest.approx(39 * MU0 * 0.1 * math.log(3.0), rel=1e-9)


@pytest.mark.parametrize("mu_i_r,eta_r,H_m", [(200.0, 0.5, 40.0), (5000.0, 30.0, 2.0)])
def test_rayleigh_identities(mu_i_r, eta_r, H_m):
    out = ref.rayleigh_identities(MU0 * mu_i_r, MU0 * eta_r, H_m)
    assert out["reversible"] == pytest.approx(out["reversible_closed"], rel=1e-6)  # one-sided step 1e-6 H_m
    assert out["differential"] == pytest.approx(out["differential_closed"], rel=1e-9)
    assert out["loss_J_m3"] == pytest.approx(out["loss_closed_J_m3"], rel=1e-12)
    assert out["tip_on_initial_curve"] <= 1e-15 * MU0 * mu_i_r * H_m
    assert out["loop_closes"] == 0.0
    # the differential permeability of the initial curve exceeds the reversible one by 2 eta H_m
    assert out["differential_closed"] - out["reversible_closed"] == pytest.approx(2 * MU0 * eta_r * H_m, rel=1e-12)


def test_object_table_rows():
    """The sampled curve the object-law tests use: increasing B, the closed form at every row to the stored 12
    digits, the last row in saturation (differential relative permeability below 1.01)."""
    Ms = C.FK_JS_T / MU0
    a = Ms / (C.FK_MU_R - 1)
    assert all(b2 > b1 for b1, b2 in zip(C.FK_B, C.FK_B[1:]))
    for H, B in zip(C.FK_H, C.FK_B):
        assert B == pytest.approx(MU0 * (H + Ms * H / (a + H)), rel=1e-11, abs=1e-15)
    assert 1 + Ms * a / (a + C.FK_H[-1]) ** 2 < 1.01
