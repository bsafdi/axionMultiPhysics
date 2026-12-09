"""Independent references for small-signal (incremental) problems about a static bias in nonlinear magnetic material.

Python only (numpy, scipy). Nothing here calls or copies engine code. The tests of the small-signal models of the
pickup problems and of the inductances of designs with nonlinear iron (tests/test_small_signal_axi.py,
tests/test_small_signal_3d.py) compare the engines with what this module computes.

A law is isotropic and anhysteretic: H = nu(|B|) B. Its small-signal (incremental) relation about a bias B is
dH = K dB with the tangent tensor

    K = dH/dB = nu_s (I - e e^T) + nu_d e e^T,     e = B / |B|,  nu_s = H(|B|)/|B|,  nu_d = dH/dB(|B|),

which is the "differential" model: the differential reluctivity along the bias, the secant one
across it (the classical result for the incremental permeability of an isotropic material; e.g. Bozorth,
Ferromagnetism, 1951, ch. 18). It equals nu I + 2 (dnu/dB^2) B B^T, the Newton tangent of the static solve, so the
small-signal response of the discrete problem is also the derivative of the large-signal solution with respect to its
sources (the finite-difference reference of the tests). The "secant" model is nu_s I.

Contents:

* ``ScalarLaw``: an adapter that gives H(B), dH/dB(B) and B(H) of any law of benchmarks/nonlinear_magnetic_reference.py
  (knee, legacy table, linear) or of the object table's reference (tests/reference/bh_object_table_reference.py).
* ``tangent`` / ``secant``: the 3x3 tensors; ``incremental_mu_r``: the relative permeabilities along and across.
* ``ellipsoid_increment``: a uniformly magnetized ellipsoid with demagnetizing tensor N (principal frame) in a
  uniform field. The large-signal state solves mu0 (I - N) H(B_in) + N B_in = B0; its derivative is
  dB_in = [mu0 (I - N) K + N]^-1 dB0 with K the tangent at B_in. ``ellipsoid_finite_difference`` differentiates the
  large-signal closed form numerically (a self-check of the incremental closed form). The induced moment of a sphere
  of radius a for a small uniform field dB0 along the bias is dm = 4 pi a^3 (mu - 1)/(mu + 2) dB0/mu0 with
  mu = mu_d,r (along) or mu_s,r (across): a biased sphere answers a small signal along its bias like a linear sphere of
  relative permeability mu_d,r.
* ``ring_core_increment``: a toroidal core of rectangular cross-section r0..r1, height h, enclosed by a toroidal
  (poloidal-current) winding of NI ampere-turns. The bias is H(r) = NI/(2 pi r), exact for any law (Ampere's law in a
  current-free region of the winding's hole). A second winding (or a readout port) enclosing the same core sees
  toroidal small-signal fields parallel to the bias, so the core adds
  dL = (h / 2 pi) int_r0^r1 (mu_inc(H(r)) - mu0) dr / r per turn squared, mu_inc = dB/dH (differential) or B/H
  (secant; also the apparent inductance Lambda/I of the bias winding).
* ``sleeve_increment``: a superconducting ring of major radius R and wire radius rho_w inside a coaxial iron sleeve
  (outer radius rho_i). The readout current I on the ring makes a field around the wire. With the ring's own static
  current I0 as the bias the bias is parallel to the small signal everywhere in the sleeve (H0 = I0/(2 pi rho)); with
  a toroidal bias winding around the sleeve the bias H = NI/(2 pi r) is transverse to it. In the straight-wire limit
  H = I/(2 pi rho) in the sleeve for any law (Ampere and the cylindrical symmetry), so the sleeve adds
  dL = int (mu_inc - mu0) (1/(2 pi rho))^2 dV, evaluated here over the torus (dV = 2 pi r rho drho dpsi,
  r = R + rho cos psi); the toroidal corrections are O((rho_i/R)^2). The surface-loss factor Gamma = oint |H_t|^2 dA
  / I^2 on the wire is the vacuum value in the same limit (H_t = I/(2 pi rho_w) whatever the permeability).
* Rayleigh's law of the initial curve, B = mu_i H + eta H^2, and its symmetric minor loop of amplitude H_m,
  B = (mu_i + eta H_m) H +- eta (H_m^2 - H^2)/2 (Rayleigh 1887; Bozorth, ch. 18; Jiles, Introduction to Magnetism
  and Magnetic Materials, 1991, ch. 5): the reversible permeability at the loop tip is mu_i, the differential
  permeability of the initial curve is mu_i + 2 eta H, the loss per cycle is (4/3) eta H_m^3. ``rayleigh_*``
  compute these by numerical differentiation and integration of the loop, as a check of the identities the tests use.

Units SI. mu0 is the engine's value (cpp/include/axionmultiphysics/units.hpp, CODATA 2018).

``python tests/reference/small_signal_reference.py`` prints the self-checks.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy import integrate, optimize

MU0 = 1.25663706212e-6
NU_VAC = 1.0 / MU0
ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------------------------ laws
class ScalarLaw:
    """Scalar H(B), dH/dB(B), B(H) of a law object.

    Accepts the laws of benchmarks/nonlinear_magnetic_reference.py (methods H, dHdB, B_of_H, vectorized) and the object
    table's reference TableLaw (H_of_B, dHdB, B_of_H, scalar)."""

    def __init__(self, law):
        self.law = law
        self._H = getattr(law, "H_of_B", None) or law.H

    def H(self, B: float) -> float:
        return float(self._H(float(B))) if B > 0 else 0.0

    def dHdB(self, B: float) -> float:
        return float(self.law.dHdB(float(B)))

    def B_of_H(self, H: float) -> float:
        return float(self.law.B_of_H(float(H))) if H > 0 else 0.0

    def nu_secant(self, B: float) -> float:
        return self.H(B) / B if B > 0 else self.dHdB(0.0)

    def mu_secant_of_H(self, H: float) -> float:
        return self.B_of_H(H) / H if H > 0 else 1.0 / self.dHdB(0.0)

    def mu_differential_of_H(self, H: float) -> float:
        return 1.0 / self.dHdB(self.B_of_H(H))


def object_table_law(H_A_m, B_T, **kw):
    """The object table's reference law (tests/reference/bh_object_table_reference.py, present once the object B-H
    table is merged), wrapped."""
    sys.path.insert(0, str(ROOT / "tests" / "reference"))
    import bh_object_table_reference as bt  # noqa: E402
    return ScalarLaw(bt.TableLaw(H_A_m, B_T, **kw))


def legacy_law(material: dict) -> ScalarLaw:
    """The law of a legacy design-format material (knee, string table, linear) from the closed-form module."""
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import nonlinear_magnetic_reference as nmr  # noqa: E402
    return ScalarLaw(nmr.law_from_material(material))


# ------------------------------------------------------------------------------------------------------- tensors
def tangent(law: ScalarLaw, B) -> np.ndarray:
    """The tangent dH/dB at the bias B (3-vector): nu_s (I - e e^T) + nu_d e e^T."""
    B = np.asarray(B, float)
    b = float(np.linalg.norm(B))
    if b == 0.0:
        return law.dHdB(0.0) * np.eye(3)
    e = B / b
    nu_s, nu_d = law.nu_secant(b), law.dHdB(b)
    return nu_s * (np.eye(3) - np.outer(e, e)) + nu_d * np.outer(e, e)


def secant(law: ScalarLaw, B) -> np.ndarray:
    b = float(np.linalg.norm(np.asarray(B, float)))
    return law.nu_secant(b) * np.eye(3)


def incremental_mu_r(law: ScalarLaw, b: float) -> dict:
    """Relative incremental permeabilities at |B| = b: along the bias (differential) and across it (secant)."""
    return {"parallel": 1.0 / (MU0 * law.dHdB(b)), "transverse": 1.0 / (MU0 * law.nu_secant(b))}


# ------------------------------------------------------------------------------------------------------ ellipsoid
def ellipsoid_state(law: ScalarLaw, N, B0) -> np.ndarray:
    """Interior B of an ellipsoid (demagnetizing factors N along the principal axes) in the uniform field B0: the
    minimum of the convex function mu0 w(|B|) + sum_i [N_i B_i^2 / 2 - B0_i B_i] / (1 - N_i) (its gradient is
    mu0 H(B) + (N B - B0)/(1 - N), zero at the state), found by Newton with the exact Hessian."""
    N, B0 = np.asarray(N, float), np.asarray(B0, float)
    B = B0.copy()
    for _ in range(200):
        b = float(np.linalg.norm(B))
        Hv = (law.H(b) / b) * B if b > 0 else np.zeros(3)
        g = MU0 * Hv + (N * B - B0) / (1.0 - N)
        Hm = MU0 * tangent(law, B) + np.diag(N / (1.0 - N))
        step = np.linalg.solve(Hm, g)
        B = B - step
        if np.linalg.norm(step) <= 1e-15 * max(1.0, float(np.linalg.norm(B))):
            break
    return B


def ellipsoid_increment(law: ScalarLaw, N, B_in) -> np.ndarray:
    """dB_in/dB0 at the interior bias B_in: [mu0 (I - N) K + N]^-1 (N diagonal in the principal frame)."""
    N = np.diag(np.asarray(N, float))
    return np.linalg.inv(MU0 * (np.eye(3) - N) @ tangent(law, B_in) + N)


def ellipsoid_finite_difference(law: ScalarLaw, N, B0, h: float = 1e-6) -> np.ndarray:
    """Central differences of the large-signal state with respect to B0 (columns = perturbed components)."""
    B0 = np.asarray(B0, float)
    J = np.zeros((3, 3))
    for k in range(3):
        d = np.zeros(3)
        d[k] = h
        J[:, k] = (ellipsoid_state(law, N, B0 + d) - ellipsoid_state(law, N, B0 - d)) / (2 * h)
    return J


def sphere_response(mu_r: float) -> float:
    """(mu - 1)/(mu + 2): the induced moment of a sphere of radius a in a uniform field H0 is 4 pi a^3 times this
    times H0."""
    return (mu_r - 1.0) / (mu_r + 2.0)


# ------------------------------------------------------------------------------------------------------ ring core
def ring_core_increment(law: ScalarLaw, NI: float, r0: float, r1: float, h: float) -> dict:
    """The core's share of the inductance per turn squared of a winding (or port) enclosing a toroidal core biased by
    a toroidal winding of NI ampere-turns: incremental (dB/dH) and secant (B/H; the apparent inductance of the bias
    winding), each minus the vacuum value (h / 2 pi) ln(r1/r0) mu0. Adaptive quadrature to 1e-13."""
    def mu_d(r):
        return law.mu_differential_of_H(NI / (2 * math.pi * r))

    def mu_s(r):
        return law.mu_secant_of_H(NI / (2 * math.pi * r))

    out = {}
    for key, f in (("differential", mu_d), ("secant", mu_s)):
        val, err = integrate.quad(lambda r: (f(r) - MU0) / r, r0, r1, epsabs=0.0, epsrel=1e-13, limit=500)
        out[key] = h / (2 * math.pi) * val
        out[key + "_quad_error"] = h / (2 * math.pi) * err
    out["H_range_A_m"] = [NI / (2 * math.pi * r1), NI / (2 * math.pi * r0)]
    out["B_range_T"] = [law.B_of_H(NI / (2 * math.pi * r1)), law.B_of_H(NI / (2 * math.pi * r0))]
    return out


# ------------------------------------------------------------------------------------------------- wire in sleeve
def sleeve_increment(law: ScalarLaw, R: float, rho_w: float, rho_i: float, *, I0: float = 0.0, NI: float = 0.0,
                     model: str = "differential") -> float:
    """The sleeve's share of the readout inductance of a ring in a coaxial iron sleeve (straight-wire field over the
    torus, module docstring). Bias: the ring's own static current I0 (parallel: H0 = I0 / (2 pi rho)) or a toroidal
    winding of NI ampere-turns around the sleeve (transverse: H0 = NI / (2 pi r)); give one of them.
    model: "differential" (the tangent's component along the small signal) or "secant"."""
    if (I0 == 0.0) == (NI == 0.0):
        raise ValueError("give exactly one of I0 (parallel bias) and NI (transverse bias)")

    def mu_inc(rho, psi):
        r = R + rho * math.cos(psi)
        if I0 != 0.0:
            H0 = abs(I0) / (2 * math.pi * rho)
            return law.mu_differential_of_H(H0) if model == "differential" else law.mu_secant_of_H(H0)
        H0 = abs(NI) / (2 * math.pi * r)
        return law.mu_secant_of_H(H0)  # transverse: the tangent's transverse component is the secant

    def f(psi, rho):
        r = R + rho * math.cos(psi)
        return (mu_inc(rho, psi) - MU0) * (1.0 / (2 * math.pi * rho)) ** 2 * 2 * math.pi * r * rho

    val, _ = integrate.dblquad(f, rho_w, rho_i, 0.0, 2 * math.pi, epsabs=0.0, epsrel=1e-10)
    return val


# ------------------------------------------------------------------------------------------------------- Rayleigh
def rayleigh_initial(mu_i: float, eta: float, H):
    return mu_i * H + eta * H * H


def rayleigh_branches(mu_i: float, eta: float, H_m: float, H):
    """Descending (+) and ascending (-) branches of the symmetric minor loop of amplitude H_m."""
    base = (mu_i + eta * H_m) * H
    return base + eta * (H_m ** 2 - H ** 2) / 2.0, base - eta * (H_m ** 2 - H ** 2) / 2.0


def rayleigh_identities(mu_i: float, eta: float, H_m: float) -> dict:
    """Reversible permeability at the loop tip (slope of the descending branch at H_m, one-sided differences),
    differential permeability of the initial curve at H_m, and the loss per cycle oint H dB (quadrature), each with
    its closed form."""
    h = 1e-6 * H_m
    desc = lambda H: rayleigh_branches(mu_i, eta, H_m, H)[0]  # noqa: E731
    asc = lambda H: rayleigh_branches(mu_i, eta, H_m, H)[1]  # noqa: E731
    rev = (desc(H_m) - desc(H_m - h)) / h
    dif = (rayleigh_initial(mu_i, eta, H_m + h) - rayleigh_initial(mu_i, eta, H_m - h)) / (2 * h)
    # oint H dB = int_{-Hm}^{Hm} H (dB_asc/dH - dB_desc/dH) dH  (ascending branch traversed upward)
    dasc = lambda H: (mu_i + eta * H_m) + eta * H  # noqa: E731
    ddesc = lambda H: (mu_i + eta * H_m) - eta * H  # noqa: E731
    loss, _ = integrate.quad(lambda H: H * (dasc(H) - ddesc(H)), -H_m, H_m, epsabs=0.0, epsrel=1e-13)
    tip_closes = abs(desc(H_m) - asc(H_m)) + abs(desc(-H_m) - asc(-H_m))
    return {"reversible": rev, "reversible_closed": mu_i, "differential": dif, "differential_closed": mu_i + 2 * eta * H_m,
            "loss_J_m3": loss, "loss_closed_J_m3": 4.0 / 3.0 * eta * H_m ** 3,
            "tip_on_initial_curve": abs(desc(H_m) - rayleigh_initial(mu_i, eta, H_m)), "loop_closes": tip_closes}


# ------------------------------------------------------------------------------------------------- self-checks
# the legacy string table of tests/data/background_nonlinear_axi/sphere_uniform.json (a soft steel, H in A/m)
LEGACY_TABLE = {"B": [0.0, 0.3, 0.8, 1.2, 1.45, 1.6, 1.7, 2.2],
                "H": [0.0, 60.0, 150.0, 400.0, 1500.0, 6000.0, 20000.0, 417887.35772973835]}


def self_checks() -> dict:
    """Numbers the tests assert: the tangent's eigen-structure, the ellipsoid increment against differences of the
    large-signal closed form, the ring-core quadrature against Simpson's rule, the Rayleigh identities."""
    knee = legacy_law({"kind": "iron", "bh": "knee", "mu_r": 1000.0, "B_sat": 2.0})
    out = {}
    B = np.array([0.3, -0.4, 2.2])
    K = tangent(knee, B)
    e = B / np.linalg.norm(B)
    t = np.cross(e, [1.0, 0.0, 0.0])
    t /= np.linalg.norm(t)
    out["tangent_along"] = float(e @ K @ e) * MU0
    out["tangent_across"] = float(t @ K @ t) * MU0
    out["tangent_asymmetry"] = float(np.abs(K - K.T).max() / np.abs(K).max())
    for N, B0 in (((1 / 3, 1 / 3, 1 / 3), (0.0, 0.0, 1.0)), ((0.2, 0.3, 0.5), (0.3, 0.5, 0.9))):
        Bin = ellipsoid_state(knee, N, B0)
        J_cf = ellipsoid_increment(knee, N, Bin)
        J_fd = ellipsoid_finite_difference(knee, N, B0)
        out[f"ellipsoid_fd_error_{N[2]:.3f}"] = float(np.abs(J_cf - J_fd).max() / np.abs(J_cf).max())
    table = legacy_law({"kind": "iron", "bh": "table", "B": LEGACY_TABLE["B"], "H": LEGACY_TABLE["H"]})
    rc = ring_core_increment(table, NI=2 * math.pi * 0.1 * 400.0, r0=0.08, r1=0.12, h=0.1)
    r = np.linspace(0.08, 0.12, 20001)
    simpson = integrate.simpson((np.array([table.mu_differential_of_H(400.0 * 0.1 / x) for x in r]) - MU0) / r, x=r)
    out["ring_core_differential"] = rc["differential"]
    out["ring_core_secant"] = rc["secant"]
    out["ring_core_simpson_error"] = abs(rc["differential"] - 0.1 / (2 * math.pi) * simpson) / abs(rc["differential"])
    out["sleeve_parallel_differential"] = sleeve_increment(table, 0.1, 0.004, 0.012, I0=2 * math.pi * 0.008 * 400.0)
    out["sleeve_parallel_secant"] = sleeve_increment(table, 0.1, 0.004, 0.012, I0=2 * math.pi * 0.008 * 400.0,
                                                     model="secant")
    out["rayleigh"] = rayleigh_identities(mu_i=MU0 * 200.0, eta=MU0 * 0.5, H_m=40.0)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(self_checks(), indent=1))
