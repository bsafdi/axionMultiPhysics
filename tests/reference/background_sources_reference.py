"""Independent references for general background fields and for the pickup flux Psi with an exterior term.

Every quantity is computed here by a route different from the one the engine codes (cpp/src/background_sources.cpp
and the Psi pass of the 3D engine), and nothing calls or copies the engine or python/axionmultiphysics/background.py:

* **Circular loop** (radius a, current I right-handed about its axis e3): the Biot-Savart integral by adaptive
  quadrature (scipy ``quad``) in the meridional frame, with the integrand paired over (p, pi - p) so that the
  cancellation near the axis is done analytically (the plain integrand loses every digit of A_phi and B_rho below
  rho ~ 1e-6 a), with breakpoints that resolve the wire's nearest point; the series about the axis to second order
  in rho; the textbook complete-elliptic form (scipy ``ellipkm1``, ``ellipe``) as a second route near the wire.
  For a loop in any frame: the Cartesian Biot-Savart integral by the trapezoid rule of the periodic integrand (which
  converges geometrically) for B, A and the gradient of B.
* **Scalar potential of the loop** (H = -grad chi, amperes): the solid angle of the disc by direct quadrature (the
  radial integral in closed form), on both branches.
* **Point dipole and uniform field**: closed forms (Jackson, Classical Electrodynamics 3rd ed., 5.55, 5.56); checked
  here by finite differences and against the loop far away.
* **A on a box** (``GridA``): the C1 tricubic interpolant written from the text of the design note (five-point
  Lagrange slopes per axis, the window shifted at the ends; cubic Hermite per cell; tensor product), and B = curl A.
* **Exterior term of Psi**: real orthonormal spherical harmonics from ``scipy.special.sph_harm_y`` (not the engine's
  recurrence), the moments of B_pick . n and A_bg . n on the domain sphere, E by the series and, for a filamentary
  pickup loop, by direct quadrature of oint psi_p (A_bg . n) dS with the pickup's own scalar potential; the total
  Psi by the flux of the free-space potential A_bg through the pickup's disc (`disc_flux`).

Units: SI. ``MU0`` is the engine's constant (CODATA 2018), so that relative comparisons below 1e-9 are meaningful.
The Psi convention is the engine's: Psi_SI = (1/I_p) int A_pick . B_tot dV; for a filamentary pickup loop of disc D
it is Psi_SI = MU0 * int_D A_C . n dS, A_C the free-space potential of the background.

Run ``python tests/reference/background_sources_reference.py`` to print the self-checks and (re)write
``cpp/tests/data/background_sources_reference.json`` (the C++ unit test's reference values).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import integrate, special

MU0 = 1.25663706212e-6  # the engine's mu0 (cpp/include/axionmultiphysics/units.hpp)
ROOT = Path(__file__).resolve().parents[2]
CPP_DATA = ROOT / "cpp" / "tests" / "data" / "background_sources_reference.json"


# ======================================================================================== frames
def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if not n > 0:
        raise ValueError("zero vector")
    return v / n


def frame(axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A right-handed orthonormal frame (e1, e2, e3) with e3 along `axis`. e1 is the reference's own choice (from the
    coordinate axis least aligned with e3); results never depend on it."""
    e3 = unit(axis)
    t = np.eye(3)[int(np.argmin(np.abs(e3)))]
    e1 = unit(t - (t @ e3) * e3)
    e2 = np.cross(e3, e1)
    return e1, e2, e3


def rotation(axis, angle_deg: float) -> np.ndarray:
    """Rodrigues rotation matrix about `axis` by `angle_deg` (right-handed)."""
    k = unit(axis)
    th = math.radians(angle_deg)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


# ======================================================================================== the loop, meridional frame
def _breakpoints(a: float, rho: float, z: float, upper: float) -> list[float]:
    """Geometric breakpoints in the angle p from the wire's nearest point (p = 0) up to `upper`."""
    delta = math.hypot(a - rho, z)
    w = delta / max(a, rho, 1e-300)
    pts = []
    x = max(w, 1e-14)
    while x < upper:
        pts.append(x)
        x *= 8.0
    return pts


def _quad(f, lo, hi, points):
    pts = [p for p in points if lo < p < hi]
    edges = [lo] + pts + [hi]
    total = 0.0
    for u, v in zip(edges[:-1], edges[1:]):
        total += integrate.quad(f, u, v, epsabs=0.0, epsrel=2e-14, limit=400)[0]
    return total


def loop_meridional(a: float, rho: float, z: float, current: float = 1.0) -> tuple[float, float, float]:
    """(psi = rho A_phi, B_rho, B_z) of a circular loop of radius a in the plane z = 0, centred on the axis, current
    right-handed about +z, at (rho, z) >= 0 in rho. Biot-Savart by quadrature with the (p, pi - p) pairing:

    A_phi = (mu0 I a / 4 pi) int_0^{2pi} cos p D^{-1/2} dp,  B_rho = (mu0 I a z / 4 pi) int cos p D^{-3/2} dp,
    B_z = (mu0 I a / 4 pi) int (a - rho cos p) D^{-3/2} dp,  D(p) = a^2 + rho^2 + z^2 - 2 a rho cos p.

    With D1 = D(p), D2 = D(pi - p) and D2 - D1 = 4 a rho cos p, the odd parts are written without cancellation:
    D1^{-1/2} - D2^{-1/2} = (D2 - D1) / (sqrt(D1 D2) (sqrt D1 + sqrt D2)) and
    D1^{-3/2} - D2^{-3/2} = (D2 - D1)(D1 + sqrt(D1 D2) + D2) / ((sqrt D1 + sqrt D2)(D1 D2)^{3/2}).
    """
    c = MU0 * current * a / (4 * math.pi)
    s = a * a + rho * rho + z * z
    D = lambda p: s - 2 * a * rho * math.cos(p)  # noqa: E731
    pts = _breakpoints(a, rho, z, math.pi / 2)

    def fA(p):
        d1, d2 = D(p), D(math.pi - p)
        q = math.sqrt(d1 * d2)
        return math.cos(p) * (4 * a * rho * math.cos(p)) / (q * (math.sqrt(d1) + math.sqrt(d2)))

    def fBr(p):
        d1, d2 = D(p), D(math.pi - p)
        q = math.sqrt(d1 * d2)
        return math.cos(p) * (4 * a * rho * math.cos(p)) * (d1 + q + d2) / ((math.sqrt(d1) + math.sqrt(d2)) * q ** 3)

    def fBz(p):
        return (a - rho * math.cos(p)) * D(p) ** -1.5

    # int_0^{2pi} = 2 int_0^pi (even in p); int_0^pi g(p) dp for odd-in-cos parts = int_0^{pi/2} [g(p) + g(pi - p)]
    Aphi = 2 * c * _quad(fA, 0.0, math.pi / 2, pts)
    Br = 2 * c * z * _quad(fBr, 0.0, math.pi / 2, pts) if rho > 0 else 0.0
    Bz = 2 * c * _quad(fBz, 0.0, math.pi, pts + [math.pi / 2])
    return rho * Aphi, Br, Bz


def loop_near_axis(a: float, rho: float, z: float, current: float = 1.0) -> tuple[float, float, float]:
    """The series about the axis, to second order in rho (relative truncation O(rho^4 / s^2), s = a^2 + rho^2 + z^2):
    psi = mu0 I a^2 rho^2 / (4 s^1.5) [1 + (15/8) a^2 rho^2 / s^2],
    B_rho = 3 mu0 I a^2 rho z / (4 s^2.5) [1 + (35/8) a^2 rho^2 / s^2],
    B_z = mu0 I a^2 / 4 [2 s^-1.5 - 3 rho^2 s^-2.5 + (15/2) a^2 rho^2 s^-3.5]
    (from the expansion of D^{-1/2} in 2 a rho cos p / s; s kept exact)."""
    s = a * a + rho * rho + z * z
    k = MU0 * current * a * a
    psi = k * rho * rho / (4 * s ** 1.5) * (1 + 15 / 8 * a * a * rho * rho / s ** 2)
    Br = 3 * k * rho * z / (4 * s ** 2.5) * (1 + 35 / 8 * a * a * rho * rho / s ** 2)
    Bz = k / 4 * (2 * s ** -1.5 - 3 * rho * rho * s ** -2.5 + 7.5 * a * a * rho * rho * s ** -3.5)
    return psi, Br, Bz


def loop_textbook(a: float, rho: float, z: float, current: float = 1.0) -> tuple[float, float, float]:
    """The complete-elliptic form (Smythe 7.10; Jackson 5.37) with scipy's K (``ellipkm1``, accurate as k -> 1) and E:
    accurate near the wire, where the paired quadrature is slow; it cancels near the axis (not used there)."""
    s = a * a + rho * rho + z * z
    al2 = (a - rho) ** 2 + z * z
    be = math.sqrt((a + rho) ** 2 + z * z)
    k2 = 4 * a * rho / be ** 2
    K = special.ellipkm1(al2 / be ** 2)
    E = special.ellipe(k2)
    c = MU0 * current / (2 * math.pi)
    psi = c * ((s / be) * K - be * E)
    Br = c * z / (al2 * be * rho) * (s * E - al2 * K) if rho > 0 else 0.0
    Bz = c / (al2 * be) * ((a * a - rho * rho - z * z) * E + al2 * K)
    return psi, Br, Bz


def loop_near_wire(a: float, rho: float, z: float, current: float = 1.0) -> tuple[float, float, float]:
    """A third route, for points near the wire: the meridional integrals with t = tan(p/2) = q u,
    q = sqrt(al2)/be (al2 = (a - rho)^2 + z^2, be^2 = (a + rho)^2 + z^2), so that D (1 + t^2) = al2 (1 + u^2) and the
    wire's peak has unit width in u; a - rho cos p = ((a - rho) + (a + rho) t^2)/(1 + t^2) without cancellation;
    geometric breakpoints in u up to 1/q, the tail by u = 1/w. Slow far from the wire; used to confirm the textbook
    form there."""
    al2 = (a - rho) ** 2 + z * z
    be = math.sqrt((a + rho) ** 2 + z * z)
    q = math.sqrt(al2) / be
    c = MU0 * current * a / (4 * math.pi)

    def parts(u):
        t2 = (q * u) ** 2
        return (1 - t2) / (1 + t2), al2 * (1 + u * u) / (1 + t2), 2 * q / (1 + t2), t2

    edges = [0.0]
    x = 1.0
    while x < 1 / q:
        edges.append(x)
        x *= 4.0
    edges.append(1 / q)

    def Q(f):
        tot = sum(integrate.quad(f, u, v, epsabs=0.0, epsrel=1e-13, limit=200)[0] for u, v in zip(edges[:-1], edges[1:]))
        return tot + integrate.quad(lambda w: f(1.0 / w) / (w * w), 0.0, q, epsabs=0.0, epsrel=1e-13, limit=200)[0]

    def fA(u):
        cp, D, j, _ = parts(u)
        return cp * D ** -0.5 * j

    def fR(u):
        cp, D, j, _ = parts(u)
        return cp * D ** -1.5 * j

    def fZ(u):
        cp, D, j, t2 = parts(u)
        return ((a - rho) + (a + rho) * t2) / (1 + t2) * D ** -1.5 * j

    return rho * 2 * c * Q(fA), 2 * c * z * Q(fR), 2 * c * Q(fZ)


def loop_reference(a: float, rho: float, z: float, current: float = 1.0) -> tuple[float, float, float]:
    """(psi, B_rho, B_z) at (rho, z), z of any sign: the paired quadrature, or within 0.05 a of the wire the textbook
    form (the paired quadrature loses accuracy there: 1e-10 at 1e-3 a, 2e-4 at 1e-6 a; the textbook form agrees with
    `loop_near_wire` to 4e-11 at 1e-6 a, the conditioning 1e-16 a/delta of a - rho)."""
    if math.hypot(a - rho, z) < 0.05 * a:
        psi, br, bz = loop_textbook(a, rho, abs(z), current)
    else:
        psi, br, bz = loop_meridional(a, rho, abs(z), current)
    return psi, (br if z >= 0 else -br), bz


def loop_on_axis_Bz(a: float, z: float, current: float = 1.0) -> float:
    return MU0 * current * a * a / (2 * (a * a + z * z) ** 1.5)


def loop_solid_angle(a: float, rho: float, z: float) -> float:
    """Solid angle (sr) of the disc of radius a (plane z = 0, centred on the axis) seen from (rho, z), z != 0:
    Omega = int_disc |z| dA / r^3, polar coordinates (s, phi) on the disc about its centre; the s integral in closed
    form, int_0^a s ds / ((s - c)^2 + q)^{3/2} = (c/q)(u1/R1 - u0/R0) - (1/R1 - 1/R0) with c = rho cos phi,
    q = rho^2 sin^2 phi + z^2, u1 = a - c, u0 = -c, R = sqrt(u^2 + q). When u0 and u1 have the same sign the first
    term cancels as q -> 0; it is then written c (u1^2 - u0^2) / (R0 R1 (u1 R0 + u0 R1)), without 1/q.
    Breakpoints resolve both the wire (width delta/a in phi) and the plane (width |z|/rho)."""
    zz = abs(z)
    if zz == 0:
        raise ValueError("on the plane of the loop the solid angle is a limit; use z != 0")

    def f(p):
        c = rho * math.cos(p)
        q = (rho * math.sin(p)) ** 2 + zz * zz
        u1, u0 = a - c, -c
        R1, R0 = math.sqrt(u1 * u1 + q), math.sqrt(u0 * u0 + q)
        if u1 * u0 > 0:
            first = c * (u1 * u1 - u0 * u0) / (R0 * R1 * (u1 * R0 + u0 * R1))
        else:
            first = (c / q) * (u1 / R1 - u0 / R0)
        return zz * (first - (1.0 / R1 - 1.0 / R0))

    pts = sorted(set(_breakpoints(a, rho, z, math.pi) +
                     _breakpoints(1.0, 1.0, zz / max(rho, a, 1e-300), math.pi)))
    return 2 * _quad(f, 0.0, math.pi, pts)


def loop_chi(a: float, rho: float, z: float, current: float = 1.0, branch: int = 0) -> float:
    """Scalar potential (A; H = -grad chi) of the loop. branch 0: chi = -sgn(z) I (2 pi - Omega) / (4 pi), continuous
    through the disc, cut on the plane of the loop outside it, tending to -+I/2 far away on the two sides;
    branch 1 (``chi_disc``): sgn(z) I Omega / (4 pi), cut on the disc, zero at infinity. Defined for z != 0."""
    om = loop_solid_angle(a, rho, z)
    sg = 1.0 if z > 0 else -1.0
    if branch == 0:
        return -sg * current * (2 * math.pi - om) / (4 * math.pi)
    return sg * current * om / (4 * math.pi)


# ======================================================================================== the loop, any frame
class Loop:
    """A circular filament: centre, axis (current right-handed about it for positive `current`), radius a."""

    def __init__(self, center, axis, radius: float, current: float):
        self.c = np.asarray(center, float)
        self.e1, self.e2, self.e3 = frame(axis)
        self.a = float(radius)
        self.I = float(current)

    def local(self, x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(z', rho, rho_hat) of points x (n, 3) in the loop's frame."""
        d = np.atleast_2d(np.asarray(x, float)) - self.c
        zp = d @ self.e3
        pr = d - np.outer(zp, self.e3)
        rho = np.linalg.norm(pr, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rh = np.where(rho[:, None] > 0, pr / np.where(rho > 0, rho, 1.0)[:, None], 0.0)
        return zp, rho, rh

    def field_quad(self, x) -> tuple[np.ndarray, np.ndarray]:
        """(B, A) at points x by the meridional paired quadrature; accurate to ~1e-15 relative (more slowly near the
        wire)."""
        zp, rho, rh = self.local(x)
        B = np.zeros((len(zp), 3))
        A = np.zeros((len(zp), 3))
        for i in range(len(zp)):
            psi, br, bz = loop_reference(self.a, rho[i], zp[i], self.I)
            B[i] = br * rh[i] + bz * self.e3
            if rho[i] > 0:
                A[i] = psi / rho[i] * np.cross(self.e3, rh[i])
        return B, A

    def field_textbook(self, x) -> tuple[np.ndarray, np.ndarray]:
        """(B, A) by the complete-elliptic form (fast; for integrals away from the loop's axis)."""
        zp, rho, rh = self.local(x)
        s = self.a ** 2 + rho ** 2 + zp ** 2
        al2 = (self.a - rho) ** 2 + zp ** 2
        be = np.sqrt((self.a + rho) ** 2 + zp ** 2)
        k2 = 4 * self.a * rho / be ** 2
        K = special.ellipkm1(al2 / be ** 2)
        E = special.ellipe(k2)
        c = MU0 * self.I / (2 * math.pi)
        psi = c * ((s / be) * K - be * E)
        with np.errstate(invalid="ignore", divide="ignore"):
            Br = np.where(rho > 0, c * zp / (al2 * be * np.where(rho > 0, rho, 1.0)) * (s * E - al2 * K), 0.0)
            Aphi = np.where(rho > 0, psi / np.where(rho > 0, rho, 1.0), 0.0)
        Bz = c / (al2 * be) * ((self.a ** 2 - rho ** 2 - zp ** 2) * E + al2 * K)
        B = Br[:, None] * rh + Bz[:, None] * self.e3
        A = Aphi[:, None] * np.cross(self.e3, rh)
        return B, A

    def field_cartesian(self, x, n: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(B, A, G) with G[k, i, j] = dB_i/dx_j, by the trapezoid rule over the loop's angle in Cartesian
        coordinates (an independent route from the meridional formulas). Geometric convergence: n is set from the
        smallest distance to the wire (keep that distance above ~1e-2 a)."""
        x = np.atleast_2d(np.asarray(x, float))
        zp, rho, _ = self.local(x)
        dmin = float(np.min(np.hypot(rho - self.a, zp)))
        if n is None:
            n = int(min(400000, max(1024, 120 * self.a / max(dmin, 1e-12))))
        p = 2 * math.pi * np.arange(n) / n
        P = self.c + self.a * (np.outer(np.cos(p), self.e1) + np.outer(np.sin(p), self.e2))  # (n, 3)
        dl = self.a * (np.outer(-np.sin(p), self.e1) + np.outer(np.cos(p), self.e2)) * (2 * math.pi / n)
        k = MU0 * self.I / (4 * math.pi)
        B = np.zeros((len(x), 3))
        A = np.zeros((len(x), 3))
        G = np.zeros((len(x), 3, 3))
        for i, xi in enumerate(x):
            R = xi - P
            r2 = np.einsum("ij,ij->i", R, R)
            r1 = np.sqrt(r2)
            inv3 = 1.0 / (r2 * r1)
            cr = np.cross(dl, R)
            A[i] = k * np.sum(dl / r1[:, None], axis=0)
            B[i] = k * np.sum(cr * inv3[:, None], axis=0)
            inv5 = inv3 / r2
            for j in range(3):
                ej = np.zeros(3)
                ej[j] = 1.0
                G[i, :, j] = k * np.sum(np.cross(dl, ej) * inv3[:, None] - 3 * cr * (R[:, j] * inv5)[:, None], axis=0)
        return B, A, G

    def chi(self, x, branch: int = 0) -> np.ndarray:
        zp, rho, _ = self.local(x)
        return np.array([loop_chi(self.a, r, z, self.I, branch) for r, z in zip(rho, zp)])

    def chi_disc_fast(self, x) -> np.ndarray:
        """chi_disc / I (the decaying branch, per unit current) by the Paxton-Heuman form with scipy's Carlson
        functions (vectorized; used only where many points are needed, e.g. on the domain sphere; checked against
        `loop_chi` in the self-checks)."""
        zp, rho, _ = self.local(x)
        a = self.a
        zz = np.abs(zp)
        be = np.sqrt((a + rho) ** 2 + zz * zz)
        al2 = (a - rho) ** 2 + zz * zz
        k2 = 4 * a * rho / be ** 2
        kc2 = al2 / be ** 2
        K = special.ellipkm1(kc2)
        E = special.ellipe(k2)
        sn = zz / np.sqrt(al2)
        c2 = (a - rho) ** 2 / al2
        Fi = sn * special.elliprf(c2, 1 - kc2 * sn * sn, 1.0)
        Ei = Fi - kc2 * sn ** 3 / 3 * special.elliprd(c2, 1 - kc2 * sn * sn, 1.0)
        L0 = 2 / np.pi * (E * Fi + K * Ei - K * Fi)
        om = np.where(rho < a, 2 * np.pi - np.pi * L0, np.pi * L0) - 2 * zz / be * K
        return np.sign(zp) * om / (4 * np.pi)

    def wire_distance(self, x) -> np.ndarray:
        zp, rho, _ = self.local(x)
        return np.hypot(rho - self.a, zp)

    def moment(self) -> np.ndarray:
        return self.I * math.pi * self.a ** 2 * self.e3


# ======================================================================================== dipole, uniform
def dipole(center, m, x) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(B, A, chi, G) of a point dipole of moment m (A m^2) at `center` (Jackson 5.55, 5.56; G = dB_i/dx_j)."""
    x = np.atleast_2d(np.asarray(x, float))
    m = np.asarray(m, float)
    r = x - np.asarray(center, float)
    rn = np.linalg.norm(r, axis=1)
    n = r / rn[:, None]
    mn = n @ m
    k = MU0 / (4 * math.pi)
    B = k * (3 * mn[:, None] * n - m) / rn[:, None] ** 3
    A = k * np.cross(m, r) / rn[:, None] ** 3
    chi = (r @ m) / (4 * math.pi * rn ** 3)
    G = np.zeros((len(x), 3, 3))
    for i in range(len(x)):
        ni = n[i]
        G[i] = 3 * k / rn[i] ** 4 * (np.outer(m, ni) + np.outer(ni, m) + mn[i] * (np.eye(3) - 5 * np.outer(ni, ni)))
    return B, A, chi, G


def uniform(B0, center, x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(B, A, chi) of a uniform field B0 whose magnet is axisymmetric about the line through `center` along B0:
    A = B0 x (x - center) / 2 (the free-space potential of the solenoid limit), chi = -B0 . (x - center) / mu0."""
    x = np.atleast_2d(np.asarray(x, float))
    B0 = np.asarray(B0, float)
    d = x - np.asarray(center, float)
    return np.tile(B0, (len(x), 1)), 0.5 * np.cross(B0, d), -(d @ B0) / MU0


# ======================================================================================== A on a box: C1 tricubic
def lagrange_slope_matrix(x) -> np.ndarray:
    """S with (S f)_i = d/dx at x_i of the Lagrange polynomial through the nodes i-2 .. i+2 (the window shifted to stay
    inside the array; through all nodes when there are fewer than five)."""
    x = np.asarray(x, float)
    n = len(x)
    w = min(5, n)
    S = np.zeros((n, n))
    for i in range(n):
        lo = min(max(i - 2, 0), n - w)
        idx = list(range(lo, lo + w))
        for k in idx:
            if k == i:
                S[i, k] = sum(1.0 / (x[i] - x[m]) for m in idx if m != i)
            else:
                num = np.prod([x[i] - x[m] for m in idx if m not in (k, i)])
                den = np.prod([x[k] - x[m] for m in idx if m != k])
                S[i, k] = num / den
    return S


class Hermite1D:
    """The C1 cubic Hermite interpolant on nodes x with the slopes of `lagrange_slope_matrix`, as weights."""

    def __init__(self, x):
        self.x = np.asarray(x, float)
        if len(self.x) < 2 or np.any(np.diff(self.x) <= 0):
            raise ValueError("nodes must be strictly increasing, at least two")
        self.S = lagrange_slope_matrix(self.x)

    def weights(self, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(W, W', inside) for points q: value = W @ f, derivative = W' @ f; zero rows outside [x0, x_{n-1}]."""
        q = np.atleast_1d(np.asarray(q, float))
        n = len(self.x)
        W = np.zeros((len(q), n))
        D = np.zeros((len(q), n))
        inside = (q >= self.x[0]) & (q <= self.x[-1])
        for k, qk in enumerate(q):
            if not inside[k]:
                continue
            i = int(np.clip(np.searchsorted(self.x, qk, side="right") - 1, 0, n - 2))
            h = self.x[i + 1] - self.x[i]
            t = (qk - self.x[i]) / h
            h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
            d00, d10, d01, d11 = 6 * t ** 2 - 6 * t, 3 * t ** 2 - 4 * t + 1, -6 * t ** 2 + 6 * t, 3 * t ** 2 - 2 * t
            W[k, i] += h00
            W[k, i + 1] += h01
            W[k] += h * (h10 * self.S[i] + h11 * self.S[i + 1])
            D[k, i] += d00 / h
            D[k, i + 1] += d01 / h
            D[k] += d10 * self.S[i] + d11 * self.S[i + 1]
        return W, D, inside


class GridA:
    """A (T m) given at the nodes of a box, interpolated as the design note's section 3.5 specifies; B = curl A.
    Arrays Ax, Ay, Az are flat with index (iz ny + iy) nx + ix (the design format's order)."""

    def __init__(self, x, y, z, Ax, Ay, Az):
        self.hx, self.hy, self.hz = Hermite1D(x), Hermite1D(y), Hermite1D(z)
        shape = (len(z), len(y), len(x))
        self.A = [np.asarray(c, float).reshape(shape) for c in (Ax, Ay, Az)]

    @classmethod
    def sample(cls, fn, x, y, z) -> "GridA":
        """Sample A = fn(points (n, 3)) -> (n, 3) at the nodes."""
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
        A = fn(pts)
        return cls(x, y, z, A[:, 0], A[:, 1], A[:, 2])

    def block(self, **extra) -> dict:
        """The design block {"type": "grid_A", ...} of these nodal values."""
        return {"type": "grid_A", "x": self.hx.x.tolist(), "y": self.hy.x.tolist(), "z": self.hz.x.tolist(),
                "Ax": self.A[0].ravel().tolist(), "Ay": self.A[1].ravel().tolist(), "Az": self.A[2].ravel().tolist(),
                **extra}

    def eval(self, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(A, B, J) at points q (n, 3); J[k, c, j] = dA_c/dx_j. Zero outside the box."""
        q = np.atleast_2d(np.asarray(q, float))
        Wx, Dx, ix = self.hx.weights(q[:, 0])
        Wy, Dy, iy = self.hy.weights(q[:, 1])
        Wz, Dz, iz = self.hz.weights(q[:, 2])
        inside = ix & iy & iz
        A = np.zeros((len(q), 3))
        J = np.zeros((len(q), 3, 3))
        for c in range(3):
            T = self.A[c]
            A[:, c] = np.einsum("pk,pj,pi,kji->p", Wz, Wy, Wx, T)
            J[:, c, 0] = np.einsum("pk,pj,pi,kji->p", Wz, Wy, Dx, T)
            J[:, c, 1] = np.einsum("pk,pj,pi,kji->p", Wz, Dy, Wx, T)
            J[:, c, 2] = np.einsum("pk,pj,pi,kji->p", Dz, Wy, Wx, T)
        A[~inside] = 0.0
        J[~inside] = 0.0
        B = np.stack([J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]], -1)
        return A, B, J


# ======================================================================================== the exterior term
def sphere_rule(nt: int, nph: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors and weights of the product rule: Gauss-Legendre in cos(theta), equal steps in phi."""
    ct, wt = np.polynomial.legendre.leggauss(nt)
    ph = 2 * np.pi * (np.arange(nph) + 0.5) / nph
    CT, PH = np.meshgrid(ct, ph, indexing="ij")
    ST = np.sqrt(1 - CT ** 2)
    W = np.outer(wt, np.full(nph, 2 * np.pi / nph))
    return np.stack([ST * np.cos(PH), ST * np.sin(PH), CT], -1).reshape(-1, 3), W.ravel()


def real_harmonics(om: np.ndarray, L: int) -> dict:
    """Orthonormal real spherical harmonics Y_lm on unit vectors om (n, 3), l = 1..L, from scipy's complex ones:
    Y_l0 = Re Y_l^0, Y_lm^c = sqrt 2 Re Y_l^m, Y_lm^s = sqrt 2 Im Y_l^m (m > 0)."""
    theta = np.arccos(np.clip(om[:, 2], -1, 1))
    phi = np.arctan2(om[:, 1], om[:, 0])
    out = {}
    for l in range(1, L + 1):
        out[(l, 0, "c")] = special.sph_harm_y(l, 0, theta, phi).real
        for m in range(1, l + 1):
            y = special.sph_harm_y(l, m, theta, phi)
            out[(l, m, "c")] = math.sqrt(2) * y.real
            out[(l, m, "s")] = math.sqrt(2) * y.imag
    return out


def exterior_series(A_fun, Bpick_fun, center, R1: float, L: int, rule=(96, 192), rule_pick=(128, 256)) -> np.ndarray:
    """E by degree (index l, E_0 = 0) for the potential A_fun (points -> (n, 3), the free-space potential on S) and a
    pickup field Bpick_fun (points -> (n, 3), per unit readout current) that is a decaying vacuum field outside S:
    E = sum_lm R1^3 b_lm a_lm / (l + 1), b_lm = int Y_lm (B_pick . n) dOmega, a_lm = int Y_lm (A . n) dOmega
    (orthonormal Y; the design's (5.2b) with n_lm = 1). Units: A in T m and B_pick in T/A give H T m^2 (Psi_SI)."""
    c = np.asarray(center, float)
    omN, wN = sphere_rule(*rule)
    omM, wM = sphere_rule(*rule_pick)
    An = np.einsum("ij,ij->i", A_fun(c + R1 * omN), omN)
    Bn = np.einsum("ij,ij->i", Bpick_fun(c + R1 * omM), omM)
    YN, YM = real_harmonics(omN, L), real_harmonics(omM, L)
    by = np.zeros(L + 1)
    for key in YN:
        l = key[0]
        by[l] += R1 ** 3 * np.sum(wM * YM[key] * Bn) * np.sum(wN * YN[key] * An) / (l + 1)
    return by


def exterior_direct(A_fun, pickup: Loop, center, R1: float, rule=(160, 320)) -> float:
    """E = (1/I_p) oint_S psi_p (A . n) dS for a filamentary pickup loop, psi_p = mu0 chi_disc (B_pick = -grad psi_p
    outside the disc), per unit readout current: Psi_SI units."""
    c = np.asarray(center, float)
    om, w = sphere_rule(*rule)
    X = c + R1 * om
    return MU0 * R1 * R1 * float(np.sum(w * pickup.chi_disc_fast(X) * np.einsum("ij,ij->i", A_fun(X), om)))


def disc_flux(A_fun, pickup: Loop, nr: int = 48, nph: int = 96) -> float:
    """Psi_SI of a filamentary pickup loop: mu0 int_disc A . e3 dS (Gauss-Legendre in r, equal steps in phi)."""
    xr, wr = np.polynomial.legendre.leggauss(nr)
    r = 0.5 * pickup.a * (xr + 1)
    wr = 0.5 * pickup.a * wr
    ph = 2 * np.pi * (np.arange(nph) + 0.5) / nph
    tot = 0.0
    for ri, wi in zip(r, wr):
        X = pickup.c + ri * (np.outer(np.cos(ph), pickup.e1) + np.outer(np.sin(ph), pickup.e2))
        tot += wi * ri * (2 * np.pi / nph) * float(np.sum(A_fun(X) @ pickup.e3))
    return MU0 * tot


def pickup_field(pickup: Loop):
    """B_pick per unit readout current of a filamentary pickup loop (T/A), for `exterior_series`."""
    unit_loop = Loop(pickup.c, pickup.e3, pickup.a, 1.0)
    return lambda X: unit_loop.field_textbook(X)[0]


def uniform_shift_parts(B0, magnet_point, pickup: Loop, center) -> dict:
    """Uniform field whose magnet axis passes through `magnet_point`, filamentary pickup inside the domain sphere of
    centre `center`. A = B0 x (x - c)/2 + a, a = B0 x (c - p)/2; the first part is azimuthal about the line through
    c (no exterior part); for the constant a the ball holds 2/3 of mu0 m . a and E the last 1/3 (design 5.2).
    Returns Psi_SI per unit pickup current: total, exterior, in-ball, and the fraction E / total."""
    B0 = np.asarray(B0, float)
    p = np.asarray(magnet_point, float)
    c = np.asarray(center, float)
    m = math.pi * pickup.a ** 2 * pickup.e3
    total = MU0 * 0.5 * float(np.cross(B0, pickup.c - p) @ m)
    a_const = 0.5 * np.cross(B0, c - p)
    E = MU0 * float(m @ a_const) / 3.0
    return {"total": total, "exterior": E, "in_ball": total - E, "fraction": E / total if total else float("nan")}


# ======================================================================================== a sphere in an axial field
def applied_coefficients_dipole(m: float, zd: float, L: int) -> np.ndarray:
    """b_l (l = 0..L) of the scalar potential chi = sum b_l r^l P_l(cos theta) (A; H = -grad chi) of a dipole m e_z
    at (0, 0, zd), for r < |zd|: from 1/|x - zd e_z| = sgn(zd) sum r^l P_l / zd^{l+1} and chi = (m/4 pi) d/dzd of it:
    b_l = -(m / 4 pi) sgn(zd) (l + 1) / zd^{l+2}."""
    l = np.arange(L + 1)
    return -(m / (4 * math.pi)) * math.copysign(1.0, zd) * (l + 1) / zd ** (l + 2)


def applied_coefficients_loop(current: float, a: float, z0: float, L: int) -> np.ndarray:
    """b_l of a coaxial loop (radius a at height z0, current right-handed about +z), for r < d = sqrt(a^2 + z0^2): the
    axial field (I a^2/2)(d^2 - 2 z z0 + z^2)^{-3/2} = (I a^2 / 2 d^3) sum C_n^{3/2}(z0/d) (z/d)^n (Gegenbauer)
    integrated: b_l = -(I a^2 / (2 l d^{l+2})) C_{l-1}^{3/2}(z0/d)."""
    d = math.hypot(a, z0)
    b = np.zeros(L + 1)
    for l in range(1, L + 1):
        b[l] = -(current * a * a / (2 * l * d ** (l + 2))) * special.eval_gegenbauer(l - 1, 1.5, z0 / d)
    return b


def interaction_potential_linear_sphere(R: float, mu_r: float, b: np.ndarray) -> float:
    """Pi_c (J) of a linear sphere (radius R at the origin, permeability mu_r) in the applied axisymmetric field of
    potential sum b_l r^l P_l (H = -grad, A): -(1/2) int M . B_applied dV with M = (mu_r - 1) H_in and the interior field
    of degree l scaled by f_l = (2l+1)/(l mu_r + l + 1); with int_ball |grad(r^l P_l)|^2 = 4 pi l R^(2l+1)/(2l+1):
    Pi_c = -2 pi mu0 (mu_r - 1) sum_l l b_l^2 R^(2l+1) / (l mu_r + l + 1)."""
    l = np.arange(len(b))
    return float(-2 * math.pi * MU0 * (mu_r - 1) * np.sum(l * np.asarray(b) ** 2 * R ** (2 * l + 1) / (l * mu_r + l + 1)))


def force_on_sphere_coaxial_loop(current: float, a: float, z0: float, R: float, mu_r: float) -> float:
    """F_z (N) on a sphere (radius R at the origin, permeability mu_r; 0: a superconductor, the Meissner limit) from a
    coaxial loop (radius a at height z0, current right-handed about +z): minus the Lorentz force of the sphere's
    reaction field on the wire, F_z = I 2 pi a mu0 H_rho(wire). The reaction's exterior potential is
    sum_l (f_l - 1) b_l R^(2l+1) r^-(l+1) P_l (b_l of applied_coefficients_loop, f_l = (2l+1)/(l mu_r + l + 1)); at
    the wire (r = d = sqrt(a^2 + z0^2), cos theta = x = z0/d, sin theta = s = a/d),
    H_rho = s sum_l c_l d^-(l+2) [(l+1) P_l(x) + x P_l'(x)] with c_l the coefficient above and P_l' = C_(l-1)^(3/2).
    Each term carries (R/d)^(2l+4) / R^3, summed until it is below 1e-18 of the sum (needs R < d)."""
    d = math.hypot(a, z0)
    x, s = z0 / d, a / d
    q = (R / d) ** 2
    if not q < 1:
        raise ValueError("the wire must lie outside the sphere")
    L = int(math.log(1e-18) / math.log(q)) + 40
    l = np.arange(1, L + 1)
    C = special.eval_gegenbauer(l - 1, 1.5, x)               # P_l'(x)
    P = special.eval_legendre(l, x)
    f = (2 * l + 1) / (l * mu_r + l + 1)
    # c_l d^-(l+2) = (f_l - 1) b_l R^(2l+1) d^-(l+2), b_l = -(I a^2 / (2 l d^(l+2))) C_(l-1)^(3/2)(x)
    cd = -(f - 1) * (current * a * a / (2 * l)) * C * q ** (l + 2.0) / R ** 3
    H_rho = s * float(np.sum(cd * ((l + 1) * P + x * C)))
    return current * 2 * math.pi * a * MU0 * H_rho


def sphere_in_axial_field(R: float, mu_r: float, b: np.ndarray, x) -> np.ndarray:
    """B (T) at points x of a sphere of radius R at the origin, of permeability mu_r (0: a superconductor, the
    Meissner limit), in the applied axisymmetric field of potential sum b_l r^l P_l. Each degree is scaled inside by
    f_l = (2l+1)/(l mu_r + l + 1) (from chi_in = A r^l, chi_out = r^l + C r^-(l+1), continuity of chi and of
    mu B_r); outside the reaction is (f_l - 1) b_l R^{2l+1} r^-(l+1) P_l."""
    x = np.atleast_2d(np.asarray(x, float))
    out = np.zeros_like(x)
    for i, p in enumerate(x):
        r = float(np.linalg.norm(p))
        rho = math.hypot(p[0], p[1])
        ct = p[2] / r if r > 0 else 1.0
        st = rho / r if r > 0 else 0.0
        Hr = Ht = 0.0
        for l in range(1, len(b)):
            f = (2 * l + 1) / (l * mu_r + l + 1)
            Pl = special.eval_legendre(l, ct)
            dP = special.lpmv(1, l, ct)        # d P_l(cos theta) / d theta (scipy's Condon-Shortley phase)
            if r < R:
                g, dg = b[l] * f * r ** l, b[l] * f * l * r ** (l - 1)
            else:
                g = b[l] * (r ** l + (f - 1) * R ** (2 * l + 1) * r ** -(l + 1))
                dg = b[l] * (l * r ** (l - 1) - (l + 1) * (f - 1) * R ** (2 * l + 1) * r ** -(l + 2))
            Hr -= dg * Pl
            Ht -= (g / r) * dP if r > 0 else 0.0
        if r == 0:
            Hr, Ht, ct, st = -b[1] * (3 / (mu_r + 2)), 0.0, 1.0, 0.0
        mu = MU0 * (mu_r if r < R else 1.0)
        cp, sp = (p[0] / rho, p[1] / rho) if rho > 0 else (1.0, 0.0)
        rhat = np.array([st * cp, st * sp, ct])
        that = np.array([ct * cp, ct * sp, -st])
        out[i] = mu * (Hr * rhat + Ht * that)
    return out


# ======================================================================================== self-checks
def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def _d4(f, x, j: int, h: float):
    """Fourth-order central difference of f (points -> array) along coordinate j."""
    e = np.zeros(3)
    e[j] = h
    return (-f(x + 2 * e) + 8 * f(x + e) - 8 * f(x - e) + f(x - 2 * e)) / (12 * h)


def self_checks(verbose: bool = True) -> dict:
    """Cross-checks of the routes above against each other and against limits; returns the worst errors."""
    out = {}
    say = print if verbose else (lambda *a, **k: None)
    a = 0.5
    # 1. paired quadrature against the near-axis series and the axis value
    w = 0.0
    for rho in (1e-12, 1e-9, 1e-6, 1e-4 * a, 1e-3 * a):
        for z in (0.3 * a, -0.7 * a, 2.0 * a):
            q = loop_meridional(a, rho, abs(z))
            s = loop_near_axis(a, rho, abs(z))
            w = max(w, max(_rel(q[i], s[i]) for i in range(3)))
    out["paired_vs_series_near_axis"] = w
    out["axis_Bz"] = max(_rel(loop_meridional(a, 0.0, z)[2], loop_on_axis_Bz(a, z)) for z in (0.0, 0.1, 1.3, 40.0))
    # 2. paired quadrature against the textbook form away from the axis, near the wire included
    w = 0.0
    for rho, z in [(0.3, 0.2), (0.45, 0.01), (0.9, -0.4), (5.0, 3.0)]:
        q = loop_meridional(a, rho, abs(z))
        t = loop_textbook(a, rho, abs(z))
        w = max(w, max(_rel(q[i], t[i]) for i in range(3) if abs(t[i]) > 0))
    out["paired_vs_textbook_away"] = w
    # near the wire: the textbook form against the t = tan(p/2) route, relative to the conditioning 1e-16 a/delta
    w = 0.0
    for d in (1e-2, 1e-3, 1e-4, 1e-6):
        for rho, z in [(a * (1 + d), 0.0), (a * (1 - d / math.sqrt(2)), a * d / math.sqrt(2)), (a, -a * d)]:
            t = loop_textbook(a, rho, abs(z))
            u = loop_near_wire(a, rho, abs(z))
            w = max(w, max(_rel(t[i], u[i]) for i in range(3) if abs(u[i]) > 0) / (1e-16 / d))
    out["textbook_vs_tan_half_near_wire_over_conditioning"] = w
    # 3. Cartesian quadrature in a tilted frame against the meridional one, and its gradient against differences
    lp = Loop([0.1, -0.2, 0.3], [0.3, -0.5, 1.0], a, 2.0e3)
    X = np.array([[0.4, 0.1, 0.2], [-0.3, 0.6, 0.9], [0.1, -0.2, 0.31], [1.5, 1.0, -0.4]])
    Bq, Aq = lp.field_quad(X)
    Bc, Ac, Gc = lp.field_cartesian(X)
    out["cartesian_vs_meridional_B"] = float(np.max(np.linalg.norm(Bc - Bq, axis=1) / np.linalg.norm(Bq, axis=1)))
    out["cartesian_vs_meridional_A"] = float(np.max(np.linalg.norm(Ac - Aq, axis=1) / np.linalg.norm(Aq, axis=1)))
    h = 1e-3
    Gd = np.zeros_like(Gc)
    for j in range(3):
        Gd[:, :, j] = _d4(lambda P: lp.field_cartesian(P, n=8192)[0], X, j, h)
    out["cartesian_gradient_vs_differences"] = float(np.max(np.abs(Gc - Gd)) / np.max(np.abs(Gc)))
    # div B = 0 and curl B = 0 from the gradient (vacuum)
    out["gradient_trace"] = float(np.max(np.abs(np.trace(Gc, axis1=1, axis2=2))) / np.max(np.abs(Gc)))
    out["gradient_asymmetry"] = float(np.max(np.abs(Gc - np.transpose(Gc, (0, 2, 1)))) / np.max(np.abs(Gc)))
    # curl A = B by differences
    Jd = np.zeros((len(X), 3, 3))
    for j in range(3):
        Jd[:, :, j] = _d4(lambda P: lp.field_cartesian(P, n=8192)[1], X, j, h)
    curlA = np.stack([Jd[:, 2, 1] - Jd[:, 1, 2], Jd[:, 0, 2] - Jd[:, 2, 0], Jd[:, 1, 0] - Jd[:, 0, 1]], -1)
    out["curl_A_vs_B"] = float(np.max(np.linalg.norm(curlA - Bc, axis=1) / np.linalg.norm(Bc, axis=1)))
    # 4. chi: -mu0 grad chi = B on both branches, and the branch relation; the disc's solid angle on the axis
    w = 0.0
    for rho, z in [(0.2, 0.3), (0.7, -0.2), (0.49, 0.05), (2.0, 1.0), (1e-8, 0.4)]:
        hh = 1e-5
        for br in (0, 1):
            dz = (loop_chi(a, rho, z + hh, 1.0, br) - loop_chi(a, rho, z - hh, 1.0, br)) / (2 * hh)
            # chi is even in rho along a line through the axis: chi(rho - hh) = chi(|rho - hh|)
            dr = (loop_chi(a, rho + hh, z, 1.0, br) - loop_chi(a, abs(rho - hh), z, 1.0, br)) / (2 * hh)
            psi, Br, Bz = loop_meridional(a, rho, abs(z))
            Br = Br if z > 0 else -Br
            w = max(w, math.hypot(-MU0 * dr - Br, -MU0 * dz - Bz) / math.hypot(Br, Bz))
    out["minus_mu0_grad_chi_vs_B"] = w
    out["axis_solid_angle"] = max(_rel(loop_solid_angle(a, 0.0, z), 2 * math.pi * (1 - abs(z) / math.hypot(z, a)))
                                  for z in (1e-3, 0.4, -3.0))
    out["paxton_vs_quadrature_chi_disc"] = max(abs(Loop([0, 0, 0], [0, 0, 1], a, 1.0).chi_disc_fast(np.array([[r, 0, z]]))[0]
                                                   - loop_chi(a, r, z, 1.0, 1)) for r, z in [(0.2, 0.3), (0.7, -0.2), (3.0, 4.0)])
    # 5. dipole: loop far away, curl A, -mu0 grad chi, gradient
    lp2 = Loop([0.0, 0.0, 0.0], [0.2, 0.4, 1.0], 0.01, 3.0)
    Xf = np.array([[1.0, 0.3, -0.2], [-0.4, -1.1, 0.5]])
    Bl, Al = lp2.field_quad(Xf)
    Bd, Ad, chid, Gdp = dipole([0, 0, 0], lp2.moment(), Xf)
    out["loop_at_100a_vs_dipole_B"] = float(np.max(np.linalg.norm(Bl - Bd, axis=1) / np.linalg.norm(Bd, axis=1)))
    hh = 1e-6
    Gdd = np.zeros_like(Gdp)
    gchi = np.zeros((len(Xf), 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = hh
        Gdd[:, :, j] = (dipole([0, 0, 0], lp2.moment(), Xf + e)[0] - dipole([0, 0, 0], lp2.moment(), Xf - e)[0]) / (2 * hh)
        gchi[:, j] = (dipole([0, 0, 0], lp2.moment(), Xf + e)[2] - dipole([0, 0, 0], lp2.moment(), Xf - e)[2]) / (2 * hh)
    out["dipole_gradient_vs_differences"] = float(np.max(np.abs(Gdd - Gdp)) / np.max(np.abs(Gdp)))
    out["dipole_minus_mu0_grad_chi_vs_B"] = float(np.max(np.linalg.norm(-MU0 * gchi - Bd, axis=1) / np.linalg.norm(Bd, axis=1)))
    # 6. the tricubic interpolant: a cubic polynomial A per variable reproduced; rate 3 of curl(I A) for a loop
    rng = np.random.default_rng(7)
    cf = rng.normal(size=(3, 4, 4, 4))

    def poly(P):
        out_ = np.zeros((len(P), 3))
        for c in range(3):
            for i in range(4):
                for j in range(4):
                    for k in range(4):
                        out_[:, c] += cf[c, i, j, k] * P[:, 0] ** i * P[:, 1] ** j * P[:, 2] ** k
        return out_

    xs = np.array([-0.3, -0.2, -0.05, 0.0, 0.1, 0.25, 0.3])  # non-uniform
    g = GridA.sample(poly, xs, xs * 0.9 + 0.01, xs * 1.1)
    Q = rng.uniform(-0.28, 0.28, size=(200, 3)) * np.array([1, 0.9, 1.1]) + np.array([0, 0.01, 0])
    Ai, _, _ = g.eval(Q)
    out["cubic_reproduced"] = float(np.max(np.abs(Ai - poly(Q))) / np.max(np.abs(poly(Q))))
    # the design note's case (12.4): a loop of radius 1.5 centred 2.3 away, the unit cube sampled with four cells of
    # padding at h = 1/8, 1/16, 1/32; its record: 1.9e-5, 2.2e-6, 2.7e-7 (rate 3.1, 3.0)
    src = Loop([0.6, 2.2, -0.4], [0.3, 1.0, 0.2], 1.5, 1.0e4)
    errs = []
    Qc = rng.uniform(-0.5, 0.5, size=(200, 3))
    Bex = src.field_textbook(Qc)[0]
    for nn in (8, 16, 32):
        xs = np.arange(-nn // 2 - 4, nn // 2 + 5) / nn
        gl = GridA.sample(lambda P: src.field_textbook(P)[1], xs, xs, xs)
        errs.append(float(np.max(np.linalg.norm(gl.eval(Qc)[1] - Bex, axis=1)) / np.max(np.linalg.norm(Bex, axis=1))))
    out["gridA_B_errors_h8_h16_h32"] = errs
    out["gridA_rates"] = [math.log2(errs[0] / errs[1]), math.log2(errs[1] / errs[2])]
    # div B = 0 of the interpolant (mixed partials): from J by differences of B
    hh = 1e-6
    Qd = Qc[:20]
    divB = np.zeros(len(Qd))
    for j in range(3):
        e = np.zeros(3)
        e[j] = hh
        divB += (gl.eval(Qd + e)[1][:, j] - gl.eval(Qd - e)[1][:, j]) / (2 * hh)
    out["gridA_divB_over_gradB"] = float(np.max(np.abs(divB)) * hh / np.max(np.abs(gl.eval(Qd)[1])))
    # 7. exterior term: series against direct quadrature for a finite pickup loop and a tilted source (design 5.2;
    #    E/total = 1.209 for this pair), and the uniform 1/3 rule
    pick = Loop([0.2, -0.1, 0.15], [0.3, -0.2, 1.0], 0.3, 1.0)
    srcL = Loop([0.6, 2.2, -0.4], [0.3, 1.0, 0.2], 1.5, 1.0 / MU0)
    Afn = lambda P: srcL.field_textbook(P)[1]  # noqa: E731
    total = disc_flux(Afn, pick)
    Ed = exterior_direct(Afn, pick, [0, 0, 0], 1.0)
    by = exterior_series(Afn, pickup_field(pick), [0, 0, 0], 1.0, 16)
    out["finite_pickup_E_over_total"] = Ed / total
    out["series_L12_vs_direct_over_total"] = abs(np.sum(by[:13]) - Ed) / abs(total)
    B0, p = np.array([0.2, 0.1, 1.0]), np.array([0.4, -0.3, 0.1])
    Au = lambda P: uniform(B0, p, P)[1]  # noqa: E731
    parts = uniform_shift_parts(B0, p, pick, [0, 0, 0])
    out["uniform_total_vs_closed_form"] = _rel(disc_flux(Au, pick), parts["total"])
    out["uniform_E_direct_vs_one_third"] = _rel(exterior_direct(Au, pick, [0, 0, 0], 1.0), parts["exterior"])
    byu = exterior_series(Au, pickup_field(pick), [0, 0, 0], 1.0, 4)
    out["uniform_series_l1_vs_one_third"] = _rel(byu[1], parts["exterior"])
    out["uniform_series_l2_to_l4_over_E"] = float(np.max(np.abs(byu[2:])) / abs(parts["exterior"]))
    # 8. the sphere's multipole solution: mu_r = 1 reproduces the applied field (dipole, loop); continuity at R
    Xs = np.array([[0.02, 0.01, 0.03], [0.05, -0.02, -0.01], [0.0, 0.0, 0.04], [0.11, 0.03, 0.05]])
    bd = applied_coefficients_dipole(40.0, 0.25, 60)
    Bd_ref = dipole([0, 0, 0.25], [0, 0, 40.0], Xs)[0]
    out["sphere_mu1_vs_dipole"] = float(np.max(np.linalg.norm(sphere_in_axial_field(0.06, 1.0, bd, Xs) - Bd_ref, axis=1)
                                             / np.linalg.norm(Bd_ref, axis=1)))
    bl = applied_coefficients_loop(500.0, 0.2, -0.15, 60)
    Bl_ref = Loop([0, 0, -0.15], [0, 0, 1], 0.2, 500.0).field_quad(Xs)[0]
    out["sphere_mu1_vs_loop"] = float(np.max(np.linalg.norm(sphere_in_axial_field(0.06, 1.0, bl, Xs) - Bl_ref, axis=1)
                                           / np.linalg.norm(Bl_ref, axis=1)))
    w = 0.0
    for th in (0.3, 1.1, 2.5):
        n = np.array([math.sin(th) * math.cos(0.4), math.sin(th) * math.sin(0.4), math.cos(th)])
        for mu_r in (0.0, 10.0):
            Bi = sphere_in_axial_field(0.06, mu_r, bd, [0.06 * (1 - 1e-9) * n])[0]
            Bo = sphere_in_axial_field(0.06, mu_r, bd, [0.06 * (1 + 1e-9) * n])[0]
            Ht_jump = np.linalg.norm(np.cross(n, Bo / MU0 - (Bi / (MU0 * mu_r) if mu_r > 0 else 0 * Bi)))
            w = max(w, abs(Bo @ n - Bi @ n) / np.linalg.norm(Bo), Ht_jump * MU0 / np.linalg.norm(Bo) if mu_r > 0 else 0.0)
    out["sphere_continuity"] = w
    Bu = sphere_in_axial_field(0.06, 10.0, np.array([0.0, -1.0 / MU0]), [[0.01, 0.02, -0.01]])[0]
    out["sphere_uniform_interior_3mu_over_mu_plus_2"] = abs(Bu[2] - 3 * 10 / 12) / (3 * 10 / 12)
    # 9. the force of a coaxial loop on the sphere (Lorentz force of the reaction field on the wire) against the
    #    derivative of the interaction potential, F_z = dPi_c/dz0 (the loop moved, the sphere fixed; four-point
    #    difference, step 1e-4 m; 100 degrees, where b_l^2 still fits a double), for a superconductor and mu_r = 10,
    #    the wire 0.008 and 0.013 m from the surface
    w = 0.0
    for mu_r in (0.0, 10.0):
        for gap in (0.008, 0.013):
            z0, hz = math.sqrt((0.05 + gap) ** 2 - 0.05 ** 2), 1e-4
            Pi = [interaction_potential_linear_sphere(0.05, mu_r, applied_coefficients_loop(2.0e4, 0.05, z0 + k * hz, 100))
                  for k in (-2, -1, 1, 2)]
            dPi = (Pi[0] - 8 * Pi[1] + 8 * Pi[2] - Pi[3]) / (12 * hz)
            w = max(w, _rel(force_on_sphere_coaxial_loop(2.0e4, 0.05, z0, 0.05, mu_r), dPi))
    out["coaxial_loop_force_vs_dPi_c"] = w
    for k, v in out.items():
        say(f"  {k:42s} {v}")
    return out


# ======================================================================================== the C++ test's reference values
def _t1_points(a: float) -> list[tuple[str, float, float]]:
    """(label, rho, z') of design 13's T1 set, for a loop of radius a."""
    pts = [("axis", 0.0, 0.37 * a), ("axis_far", 0.0, -3.0 * a), ("centre", 0.0, 0.0)]
    for r in (1e-12, 1e-9, 1e-6, 1e-3):
        pts.append((f"rho_{r:g}a", r * a, 0.41 * a))
        pts.append((f"rho_{r:g}a_below", r * a, -0.83 * a))
    for d in (1e-7, -1e-7):
        pts.append((f"rho_a(1{d:+g})", a * (1 + d), 0.3 * a))
    for d in (1e-3, 1e-6):
        pts.append((f"wire_out_{d:g}", a * (1 + d), 0.0))
        pts.append((f"wire_in_{d:g}", a * (1 - d / math.sqrt(2)), d / math.sqrt(2) * a))
        pts.append((f"wire_above_{d:g}", a, -d * a))
    pts += [("far_1e3", 800 * a, 600 * a), ("far_axisish", 3.0 * a, 1e3 * a)]
    pts += [(f"bulk_{i}", r * a, z * a) for i, (r, z) in enumerate(
        [(0.3, 0.4), (0.9, 0.05), (1.3, -0.7), (5.0, 3.0), (0.5, -0.2), (1.05, 0.02), (2.0, 1e-3), (0.2, -1.5),
         (0.75, 0.6), (1.6, 0.9), (12.0, -4.0), (0.02, 0.1), (0.98, -0.05), (3.3, -2.2), (0.6, 2.4)])]
    return pts


def _loop_rows(lp: Loop, points, gradient: bool = True) -> list[dict]:
    """Reference rows at design points x (from the stored doubles: the local coordinates are recomputed from x, so that
    a reader that rebuilds rho from x sees the same point)."""
    rows = []
    for label, x in points:
        x = np.asarray(x, float)
        zp, rho, rh = lp.local(x[None, :])
        zp, rho, rh = float(zp[0]), float(rho[0]), rh[0]
        psi, br, bz = loop_reference(lp.a, rho, zp, lp.I)
        B = br * rh + bz * lp.e3
        A = (psi / rho) * np.cross(lp.e3, rh) if rho > 0 else np.zeros(3)
        delta = math.hypot(rho - lp.a, zp)
        row = {"label": label, "x": x.tolist(), "B": B.tolist(), "A": A.tolist(), "wire_distance": delta, "rho": rho,
               "z": zp, "psi": psi}
        if zp != 0:
            row["chi0"] = loop_chi(lp.a, rho, zp, lp.I, 0)
            row["chi1"] = loop_chi(lp.a, rho, zp, lp.I, 1)
        if gradient and delta > 0.05 * lp.a and math.hypot(rho, zp) < 50 * lp.a:
            row["G"] = lp.field_cartesian(x[None, :])[2][0].tolist()
        rows.append(row)
    return rows


def cpp_reference_values() -> dict:
    """Reference values for cpp/tests/test_background_sources.cpp:

    * ``loop_default``: a loop about the z axis through the origin at the T1 points (exact frame: the near-axis values
      are tested relative to themselves);
    * ``loop_tilted``: a tilted, shifted loop at the same local points (B relative to |B|; A near the axis absolutely,
      since rho is rebuilt from x through a rotation);
    * ``dipole``: closed forms; ``far_loop``: a small loop at >= 100 radii against its dipole;
    * ``grid_A``: A of the tilted loop on a non-uniform box and the interpolant's A and B at query points (inside, in
      the end cells, on faces and nodes, outside)."""
    a, at = 0.4, 2.5e4
    ph = math.radians(37.0)
    local = _t1_points(a)
    lp0 = Loop([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], a, at)
    pts0 = [(lab, [rho * math.cos(ph), rho * math.sin(ph), zp]) for lab, rho, zp in local]
    center, axis = [0.12, -0.31, 0.27], [0.36, -0.48, 0.80]
    lp1 = Loop(center, axis, a, at)
    pts1 = [(lab, (lp1.c + zp * lp1.e3 + rho * (math.cos(ph) * lp1.e1 + math.sin(ph) * lp1.e2)).tolist())
            for lab, rho, zp in local]
    # dipole
    dc, dm = [1.2, -0.4, 0.3], [30.0, -12.0, 150.0]
    Xd = np.array([[0.1, 0.2, -0.3], [2.0, 1.0, 1.0], [1.2, -0.4, 0.8], [-3.0, 0.5, 2.5]])
    Bd, Ad, chid, Gd = dipole(dc, dm, Xd)
    dip = [{"x": Xd[i].tolist(), "B": Bd[i].tolist(), "A": Ad[i].tolist(), "chi": float(chid[i]), "G": Gd[i].tolist()}
           for i in range(len(Xd))]
    # the loop at >= 100 a against the dipole of moment I pi a^2 e3
    small = Loop([0.0, 0.1, -0.2], [0.0, 0.6, 0.8], 0.01, 40.0)
    Xf = small.c + np.array([[1.3, 0.2, -0.1], [-0.6, -1.4, 0.9], [0.0, 2.0, 0.0]])
    Bl, Al = small.field_quad(Xf)
    far = [{"x": Xf[i].tolist(), "B": Bl[i].tolist(), "A": Al[i].tolist(),
            "a_over_r": small.a / float(np.linalg.norm(Xf[i] - small.c))} for i in range(len(Xf))]
    # grid_A: a non-uniform box (6 x 7 x 5 nodes) sampled from the tilted loop's free-space A
    gx = [-0.30, -0.22, -0.05, 0.02, 0.15, 0.31]
    gy = [-0.25, -0.20, -0.12, 0.0, 0.07, 0.19, 0.26]
    gz = [-0.6, -0.45, -0.35, -0.2, -0.1]
    src = Loop([0.05, 0.9, 0.4], [0.2, 1.0, -0.3], 0.35, 1.2e4)
    g = GridA.sample(lambda P: src.field_textbook(P)[1], gx, gy, gz)
    rng = np.random.default_rng(11)
    Q = [rng.uniform([gx[0], gy[0], gz[0]], [gx[-1], gy[-1], gz[-1]]) for _ in range(30)]
    Q += [[gx[0] + 0.01, gy[1] + 0.003, gz[-1] - 0.004], [gx[-1] - 1e-3, gy[-1] - 2e-3, gz[0] + 1e-3],   # end cells
          [gx[2], gy[3], gz[1]], [gx[0], 0.01, -0.3], [gx[-1], gy[2], gz[2]],                           # node, faces
          [gx[1] + 1e-12, gy[4], gz[3] - 1e-12]]
    Qout = [[gx[0] - 1e-3, 0.0, -0.3], [0.0, gy[-1] + 0.05, -0.3], [0.0, 0.0, gz[-1] + 1e-6]]
    Ag, Bg, Jg = g.eval(np.array(Q))
    grid = g.block(gauge="free_space")
    grid["points"] = [{"x": list(map(float, Q[i])), "A": Ag[i].tolist(), "B": Bg[i].tolist(), "J": Jg[i].tolist()}
                      for i in range(len(Q))] + [{"x": q, "A": [0.0] * 3, "B": [0.0] * 3, "outside": True} for q in Qout]
    grid["source"] = {"center": src.c.tolist(), "axis": src.e3.tolist(), "radius": src.a, "ampere_turns": src.I}
    return {"generator": "tests/reference/background_sources_reference.py (cpp_reference_values)",
            "mu0": MU0,
            "loop_default": {"center": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "radius": a, "ampere_turns": at,
                             "points": _loop_rows(lp0, pts0)},
            "loop_tilted": {"center": center, "axis": axis, "radius": a, "ampere_turns": at,
                            "points": _loop_rows(lp1, pts1)},
            "dipole": {"center": dc, "moment_A_m2": dm, "points": dip},
            "far_loop": {"center": small.c.tolist(), "axis": [0.0, 0.6, 0.8], "radius": small.a,
                         "ampere_turns": small.I, "points": far},
            "grid_A": grid}


def write_cpp_reference(path: Path = CPP_DATA) -> dict:
    data = cpp_reference_values()
    path.write_text(json.dumps(data, indent=1) + "\n")
    return data


if __name__ == "__main__":
    print("self-checks (worst relative errors unless stated):")
    self_checks(True)
    if "--no-write" not in sys.argv:
        write_cpp_reference()
        print("wrote", CPP_DATA)
