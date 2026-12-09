"""Self-checks of the closed forms of tests/reference/fullwave_permeability_reference.py (no solve, seconds): the bias
tensor and its dissipation, the Debye data, the permeable conducting sphere against its limits and the conducting
sphere of tests/test_fullwave.py, the two-stub coax against that test's closed form and the static current division,
the stub resonance's Q, the ring-core integral."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import fullwave_permeability_reference as R  # noqa: E402

CHECKS = R.self_checks()


@pytest.mark.parametrize("name", ["tensor_inverse", "tensor_symmetry", "tensor_along", "tensor_across",
                                  "dissipation_along", "dissipation_across", "sphere_static", "sphere_conducting",
                                  "coax_vacuum", "ring_core_constant"])
def test_identities_to_round_off(name):
    assert CHECKS[name] < 1e-12, (name, CHECKS[name])


def test_low_frequency_wall_integral():
    """At 1 kHz the line currents are the static division by inductance; the residue is (k l)^2 ~ 1e-10."""
    assert CHECKS["coax_gamma_static"] < 1e-8


def test_stub_resonance_quality_factor():
    """Q of a shorted stub of mu_r = 4 (1 + 0.1 i): 1/tan_m = 10 to first order (2.5e-3 at second)."""
    assert CHECKS["stub_resonance_Q"] < 5e-3


def test_debye_data_are_passive_with_their_limits():
    assert CHECKS["debye_passive"]
    d = R.debye([0.0, 1e12], 50.0, 2.0, 1e5)
    assert abs(d[0] - 50.0) < 1e-12 and abs(d[1] - 2.0) < 1e-5


def test_a_passive_sphere_dissipates():
    assert CHECKS["sphere_passive"]


def test_tensor_passivity_is_that_of_its_two_values():
    """The anti-Hermitian part of mu_t (I - b b^T) + mu_p b b^T has eigenvalues Im mu_p, Im mu_t, Im mu_t."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        b = rng.normal(size=3)
        mp, mt = complex(*rng.normal(size=2)), complex(*rng.normal(size=2))
        M = R.tensor_mu_r(b, mp, mt)
        ev = np.sort(np.linalg.eigvalsh((M - M.conj().T) / 2j))
        assert np.allclose(ev, np.sort([mp.imag, mt.imag, mt.imag]), atol=1e-12)
        assert R.passive(mp, mt) == bool(ev[0] >= 0)


def test_sphere_skin_limit():
    """Deep skin (delta << a): alpha -> -2 pi a^3 (a perfect diamagnet), whatever mu_r."""
    a = 0.05
    for mu in (1.0, 5.0 + 2.0j):
        alpha = R.sphere_polarizability(a, mu, 1e8, 1e8)
        assert abs(alpha / (-2 * math.pi * a ** 3) - 1) < 2e-2, (mu, alpha)


def test_two_stub_port_with_a_filled_line_is_the_transmission_line():
    """Without the port gap the filled two-stub port is two shorted stubs of the filled line in parallel."""
    mu, eps = 4.0 + 0.3j, 1.5 + 0.01j
    f, a, b, l1, l2 = 6e7, 0.05, 0.15, 0.6, 0.3
    k = 2 * math.pi * f / R.C0 * np.sqrt(mu * eps)
    Zc = R.coax_Zc(a, b, mu, eps)
    Z1, Z2 = -1j * Zc * np.tan(k * l1), -1j * Zc * np.tan(k * l2)
    Z = R.two_stub_port(f, a, b, 0.0, l1, l2, mu, eps)["Z"]
    assert abs(Z / (Z1 * Z2 / (Z1 + Z2)) - 1) < 1e-12
