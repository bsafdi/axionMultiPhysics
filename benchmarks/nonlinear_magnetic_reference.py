"""Closed-form references for nonlinear magnetic materials in a static background field.

Python (numpy and scipy) only; nothing here calls or copies engine code. Tests of the engines' nonlinear
magnetostatics compare with what this module computes, and the independent finite-element solver of
`nonlinear_shell_solver.py` builds on its laws and backgrounds.

Contents:

* **Laws.** The two B-H laws the design format defines for `kind: "soft_magnetic"` (docs/design_format.md; `"iron"` is
  its older name), as functions of the flux density magnitude: the knee law (`bh: "knee"`: H = B / (mu0 mu_r) up to
  B_sat, slope 1/mu0 beyond) and the table law (`bh: "table"`: a monotone piecewise cubic Hermite interpolant of H
  against B through the origin, with Fritsch-Carlson slopes, continued with slope 1/mu0 beyond the last point), and a
  linear law. Each gives H(B), dH/dB, the energy density w(B) = int_0^B H dB', the inverse B(H), dB/dH and the
  co-energy density w*(H) = int_0^H B dH' = H B - w(B). The table law follows the design format's definition, which
  the engine implements too; it is the input of a problem, not part of a solution method.
* **Ellipsoid in a uniform background.** A uniformly magnetized ellipsoid with demagnetizing factor N along the
  field: mu0 (1 - N) H(B) + N B = B0 (interior B and H parallel to B0), solved to round-off. A spheroid in an
  oblique field: the two coupled equations mu0 (1 - N_i) H_i + N_i B_i = B0_i with H = (H(|B|)/|B|) B, solved as the
  minimum of the convex function mu0 w(|B|) + sum_i [N_i B_i^2 / 2 - B0_i B_i] / (1 - N_i). Demagnetizing factors
  of a general ellipsoid from Carlson's symmetric integral R_D (scipy.special.elliprd), and of spheroids in closed
  form (Osborn 1945). The sphere's exterior field is the background plus the dipole m = (4 pi / 3) a^3 M.
* **Linear spherical shell.** The shielding factor of a uniform field, B_in / B0 = 9 mu_r / [(2 mu_r + 1)(mu_r + 2)
  - 2 (a/b)^3 (mu_r - 1)^2] (Jackson, Classical Electrodynamics, problem 5.12), and the exact response of the shell
  to every axisymmetric harmonic multipole of the background (the four interface conditions of one Legendre order).
* **Backgrounds.** An axisymmetric harmonic background as a sum of multipoles,
  B_bg = sum_l beta_l grad(r^l P_l(cos theta)): beta_1 is a uniform field B_z, beta_2 = (dB_z/dz) / 2 at the
  origin, and so on; with its field, its scalar potential and a tabulation in the design format's `grid` form.

Units are SI throughout: T, A/m, m, J/m^3.

Usage (prints the closed-form numbers of the knee-law sphere and the oblique spheroid):

    python benchmarks/nonlinear_magnetic_reference.py
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import special

MU0 = 4e-7 * math.pi
NU0 = 1.0 / MU0

__all__ = [
    "MU0", "NU0", "Law", "LinearLaw", "KneeLaw", "TableLaw", "law_from_material",
    "demagnetizing_factors", "spheroid_demagnetizing_factors", "ellipsoid_axial", "spheroid_oblique",
    "sphere_field", "linear_shell_shielding", "linear_shell_multipole", "Background", "legendre",
]


# ------------------------------------------------------------------------------------------------------ laws
class Law:
    """An isotropic, anhysteretic magnetic law, as scalar functions of the field magnitudes (vectorized).

    Subclasses give H(B), dHdB(B) and w(B) (the energy density int_0^B H dB'). The inverse B(H) defaults to a
    safeguarded Newton iteration on H(B) inside the bracket [0, B_upper(H)]; subclasses with a closed-form inverse
    override it."""

    name = "law"

    # forward direction ------------------------------------------------------------------------------------
    def H(self, B):
        raise NotImplementedError

    def dHdB(self, B):
        raise NotImplementedError

    def w(self, B):
        raise NotImplementedError

    def nu_secant(self, B):
        """H/B, with its limit dH/dB(0) at B = 0."""
        B = np.asarray(B, dtype=float)
        safe = np.where(B > 0, B, 1.0)
        return np.where(B > 0, self.H(safe) / safe, self.dHdB(np.zeros_like(B)))

    # inverse direction ------------------------------------------------------------------------------------
    def B_upper(self, H):
        """An upper bound of B(H) (a bracket for the inversion)."""
        raise NotImplementedError

    def B_of_H(self, H):
        H = np.asarray(H, dtype=float)
        shape = H.shape
        h = np.atleast_1d(H).ravel()
        lo = np.zeros_like(h)
        hi = np.asarray(self.B_upper(h), dtype=float) * np.ones_like(h)
        B = 0.5 * (lo + hi)
        act = np.arange(h.size)
        eps = np.finfo(float).eps
        for _ in range(300):
            if act.size == 0:
                break
            Ba, ha = B[act], h[act]
            f = self.H(Ba) - ha
            lo[act] = np.where(f < 0, Ba, lo[act])
            hi[act] = np.where(f > 0, Ba, hi[act])
            step = f / self.dHdB(Ba)
            conv = (np.abs(step) <= 4 * eps * np.maximum(Ba, 1e-300)) | (f == 0)
            Bn = Ba - step
            bad = ~conv & ~((Bn > lo[act]) & (Bn < hi[act]))
            Bn = np.where(bad, 0.5 * (lo[act] + hi[act]), Bn)
            done = conv | (hi[act] - lo[act] <= 4 * eps * np.maximum(hi[act], 1e-300))
            B[act] = Bn
            act = act[~done]
        return np.where(h > 0, B, 0.0).reshape(shape)

    def dBdH(self, H):
        return 1.0 / self.dHdB(self.B_of_H(H))

    def mu_secant(self, H):
        """B/H, with its limit dB/dH(0) at H = 0."""
        H = np.asarray(H, dtype=float)
        safe = np.where(H > 0, H, 1.0)
        return np.where(H > 0, self.B_of_H(safe) / safe, 1.0 / self.dHdB(np.zeros_like(H)))

    def coenergy(self, H):
        """w*(H) = int_0^H B dH' = H B(H) - w(B(H))."""
        H = np.asarray(H, dtype=float)
        B = self.B_of_H(H)
        return H * B - self.w(B)

    def mu_initial(self):
        return 1.0 / float(self.dHdB(np.array(0.0)))


class LinearLaw(Law):
    """B = mu0 mu_r H."""

    def __init__(self, mu_r: float):
        if not mu_r > 0:
            raise ValueError("mu_r must be positive")
        self.mu_r = float(mu_r)
        self.name = f"linear(mu_r={mu_r:g})"

    def H(self, B):
        return np.asarray(B, dtype=float) / (MU0 * self.mu_r)

    def dHdB(self, B):
        return np.full_like(np.asarray(B, dtype=float), 1.0 / (MU0 * self.mu_r))

    def w(self, B):
        B = np.asarray(B, dtype=float)
        return 0.5 * B * B / (MU0 * self.mu_r)

    def B_upper(self, H):
        return 2.0 * MU0 * self.mu_r * np.asarray(H, dtype=float) + 1e-300

    def B_of_H(self, H):
        return MU0 * self.mu_r * np.asarray(H, dtype=float)

    def dBdH(self, H):
        return np.full_like(np.asarray(H, dtype=float), MU0 * self.mu_r)

    def coenergy(self, H):
        H = np.asarray(H, dtype=float)
        return 0.5 * MU0 * self.mu_r * H * H


class KneeLaw(Law):
    """The design format's knee law: H = B / (mu0 mu_r) for B <= B_sat, B_sat / (mu0 mu_r) + (B - B_sat) / mu0 above.

    Its inverse is B = mu0 mu_r H up to H_sat = B_sat / (mu0 mu_r), B_sat + mu0 (H - H_sat) above. At B_sat the law
    is continuous with a kink: dH/dB jumps from 1/(mu0 mu_r) to 1/mu0 (the value used at B_sat itself is the lower
    one, as the design format's law does)."""

    def __init__(self, mu_r: float, B_sat: float):
        if not (mu_r >= 1 and B_sat > 0):
            raise ValueError("the knee law needs mu_r >= 1 and B_sat > 0")
        self.mu_r, self.B_sat = float(mu_r), float(B_sat)
        self.H_sat = self.B_sat / (MU0 * self.mu_r)
        self.name = f"knee(mu_r={mu_r:g}, B_sat={B_sat:g} T)"

    def H(self, B):
        B = np.asarray(B, dtype=float)
        return np.where(B <= self.B_sat, B / (MU0 * self.mu_r), self.H_sat + (B - self.B_sat) / MU0)

    def dHdB(self, B):
        B = np.asarray(B, dtype=float)
        return np.where(B <= self.B_sat, 1.0 / (MU0 * self.mu_r), 1.0 / MU0)

    def w(self, B):
        B = np.asarray(B, dtype=float)
        d = B - self.B_sat
        return np.where(B <= self.B_sat, 0.5 * B * B / (MU0 * self.mu_r),
                        0.5 * self.B_sat * self.H_sat + self.H_sat * d + 0.5 * d * d / MU0)

    def B_upper(self, H):
        return MU0 * np.asarray(H, dtype=float) + self.B_sat

    def B_of_H(self, H):
        H = np.asarray(H, dtype=float)
        return np.where(H <= self.H_sat, MU0 * self.mu_r * H, self.B_sat + MU0 * (H - self.H_sat))

    def dBdH(self, H):
        H = np.asarray(H, dtype=float)
        return np.where(H <= self.H_sat, MU0 * self.mu_r, MU0)

    def coenergy(self, H):
        H = np.asarray(H, dtype=float)
        d = H - self.H_sat
        return np.where(H <= self.H_sat, 0.5 * MU0 * self.mu_r * H * H,
                        0.5 * self.B_sat * self.H_sat + self.B_sat * d + 0.5 * MU0 * d * d)


class TableLaw(Law):
    """The design format's table law: a monotone cubic Hermite interpolant of H against B.

    The nodes are the table's (B, H) pairs, with (0, 0) put in front when the table does not start there. The node
    slopes are Fritsch and Carlson's (SIAM J. Numer. Anal. 17, 238, 1980): one-sided secants at the two ends, the
    mean of the neighbouring secants inside (zero where they change sign), then scaled back onto the circle of radius
    3 wherever (alpha, beta) lies outside it. Beyond the last node H continues linearly with slope 1/mu0; below
    the first node the first cubic is extrapolated (not reached for B >= 0). The energy density is the exact integral
    of the cubics (Simpson's rule is exact for them)."""

    def __init__(self, B, H):
        B = [float(x) for x in B]
        H = [float(x) for x in H]
        if len(B) != len(H) or len(B) < 3:
            raise ValueError("a B-H table needs arrays B and H of equal length >= 3")
        if B[0] != 0.0 or H[0] != 0.0:
            B, H = [0.0] + B, [0.0] + H
        Bn, Hn = np.array(B), np.array(H)
        if not (np.all(np.diff(Bn) > 0) and np.all(np.diff(Hn) > 0)):
            raise ValueError("a B-H table must be strictly increasing in B and in H")
        n = len(Bn)
        d = np.diff(Hn) / np.diff(Bn)
        m = np.zeros(n)
        m[0], m[-1] = d[0], d[-1]
        for i in range(1, n - 1):
            m[i] = 0.0 if d[i - 1] * d[i] <= 0 else 0.5 * (d[i - 1] + d[i])
        for i in range(n - 1):
            a, b = m[i] / d[i], m[i + 1] / d[i]
            s = a * a + b * b
            if s > 9.0:
                t = 3.0 / math.sqrt(s)
                m[i], m[i + 1] = t * a * d[i], t * b * d[i]
        self.Bn, self.Hn, self.m = Bn, Hn, m
        # cumulative energy at the nodes (Simpson on each cubic)
        E = np.zeros(n)
        for i in range(n - 1):
            bm = 0.5 * (Bn[i] + Bn[i + 1])
            E[i + 1] = E[i] + (Bn[i + 1] - Bn[i]) / 6.0 * (Hn[i] + 4.0 * float(self.H(bm)) + Hn[i + 1])
        self.En = E
        self.name = f"table({n} nodes, last at {Bn[-1]:g} T)"

    def _seg(self, B):
        i = np.searchsorted(self.Bn, B, side="right") - 1
        return np.clip(i, 0, len(self.Bn) - 2)

    def H(self, B):
        B = np.asarray(B, dtype=float)
        i = self._seg(B)
        h = self.Bn[i + 1] - self.Bn[i]
        t = (B - self.Bn[i]) / h
        h00, h10 = (1 + 2 * t) * (1 - t) ** 2, t * (1 - t) ** 2
        h01, h11 = t * t * (3 - 2 * t), t * t * (t - 1)
        inner = h00 * self.Hn[i] + h10 * h * self.m[i] + h01 * self.Hn[i + 1] + h11 * h * self.m[i + 1]
        return np.where(B >= self.Bn[-1], self.Hn[-1] + (B - self.Bn[-1]) / MU0, inner)

    def dHdB(self, B):
        B = np.asarray(B, dtype=float)
        i = self._seg(B)
        h = self.Bn[i + 1] - self.Bn[i]
        t = (B - self.Bn[i]) / h
        d00, d10 = 6 * t * t - 6 * t, 3 * t * t - 4 * t + 1
        d01, d11 = -6 * t * t + 6 * t, 3 * t * t - 2 * t
        inner = (d00 * self.Hn[i] + d01 * self.Hn[i + 1]) / h + d10 * self.m[i] + d11 * self.m[i + 1]
        return np.where(B >= self.Bn[-1], 1.0 / MU0, inner)

    def w(self, B):
        B = np.asarray(B, dtype=float)
        i = self._seg(B)
        bm = 0.5 * (self.Bn[i] + B)
        inner = self.En[i] + (B - self.Bn[i]) / 6.0 * (self.Hn[i] + 4.0 * self.H(bm) + self.H(B))
        d = B - self.Bn[-1]
        beyond = self.En[-1] + self.Hn[-1] * d + 0.5 * d * d / MU0
        return np.where(B >= self.Bn[-1], beyond, inner)

    def B_upper(self, H):
        H = np.asarray(H, dtype=float)
        return np.where(H >= self.Hn[-1], self.Bn[-1] + MU0 * (H - self.Hn[-1]) * (1 + 1e-12) + 1e-300,
                        self.Bn[-1])

    def B_of_H(self, H):
        """Inverse per segment: the segment from the H nodes, then a safeguarded Newton iteration on the cubic."""
        H = np.asarray(H, dtype=float)
        scalar = H.ndim == 0
        H = np.atleast_1d(H)
        out = np.empty_like(H)
        beyond = H >= self.Hn[-1]
        out[beyond] = self.Bn[-1] + MU0 * (H[beyond] - self.Hn[-1])
        hin = H[~beyond]
        if hin.size:
            i = np.clip(np.searchsorted(self.Hn, hin, side="right") - 1, 0, len(self.Hn) - 2)
            lo, hi = self.Bn[i].copy(), self.Bn[i + 1].copy()
            # start from the secant of the segment; iterate only on the points not yet converged
            B = lo + (hin - self.Hn[i]) / (self.Hn[i + 1] - self.Hn[i]) * (hi - lo)
            act = np.arange(hin.size)
            eps = np.finfo(float).eps
            for _ in range(200):
                if act.size == 0:
                    break
                Ba, ha = B[act], hin[act]
                f = self.H(Ba) - ha
                lo[act] = np.where(f < 0, Ba, lo[act])
                hi[act] = np.where(f > 0, Ba, hi[act])
                step = f / self.dHdB(Ba)
                conv = (np.abs(step) <= 4 * eps * np.maximum(Ba, 1e-300)) | (f == 0)
                Bn = Ba - step
                bad = ~conv & ~((Bn > lo[act]) & (Bn < hi[act]))
                Bn = np.where(bad, 0.5 * (lo[act] + hi[act]), Bn)
                done = conv | (hi[act] - lo[act] <= 4 * eps * hi[act])
                B[act] = Bn
                act = act[~done]
            out[~beyond] = np.where(hin > 0, B, 0.0)
        return out[0] if scalar else out


def law_from_material(mat: dict) -> Law:
    """The law of a design-format material block (`kind` soft_magnetic, or its older name iron, with `bh` knee or
    table; or `kind` linear)."""
    kind = mat.get("kind")
    if kind == "linear":
        return LinearLaw(float(mat.get("mu_r", 1.0)))
    if kind not in ("soft_magnetic", "iron"):  # "iron": the older name of the kind soft_magnetic
        raise ValueError(f"no magnetic law for material kind {kind!r}")
    bh = mat.get("bh", "knee")
    if bh == "knee":
        return KneeLaw(float(mat.get("mu_r", 1000.0)), float(mat.get("B_sat", 2.0)))
    if bh == "table":
        return TableLaw(mat["B"], mat["H"])
    raise ValueError(f"unknown bh {bh!r}")


# --------------------------------------------------------------------------------------- demagnetizing factors
def demagnetizing_factors(a: float, b: float, c: float) -> tuple[float, float, float]:
    """Demagnetizing factors (N_a, N_b, N_c) of an ellipsoid with semi-axes a, b, c (they sum to 1).

    N_a = (a b c / 2) int_0^inf ds / ((s + a^2) sqrt((s + a^2)(s + b^2)(s + c^2))) = (a b c / 3) R_D(b^2, c^2, a^2),
    with Carlson's R_D(x, y, z) = (3/2) int_0^inf dt / ((t + z) sqrt((t + x)(t + y)(t + z)))."""
    a2, b2, c2 = a * a, b * b, c * c
    pref = a * b * c / 3.0
    return (pref * float(special.elliprd(b2, c2, a2)), pref * float(special.elliprd(c2, a2, b2)),
            pref * float(special.elliprd(a2, b2, c2)))


def spheroid_demagnetizing_factors(c_over_a: float) -> tuple[float, float]:
    """(N_axis, N_perp) of a spheroid with semi-axis c along its symmetry axis and a across it (Osborn 1945).

    Prolate (c > a), e = sqrt(1 - a^2/c^2): N_axis = (1 - e^2)/e^3 (artanh(e) - e).
    Oblate (c < a), e = sqrt(a^2/c^2 - 1):  N_axis = (1 + e^2)/e^3 (e - arctan(e)).
    N_perp = (1 - N_axis) / 2. A sphere gives 1/3."""
    m = float(c_over_a)
    if not m > 0:
        raise ValueError("c/a must be positive")
    if abs(m - 1.0) < 1e-6:
        # series about the sphere in the small parameter: exact enough below |m - 1| = 1e-6 (relative 1e-12)
        return 1.0 / 3.0 - 4.0 / 15.0 * (m - 1.0), (1.0 - (1.0 / 3.0 - 4.0 / 15.0 * (m - 1.0))) / 2.0
    if m > 1:
        e = math.sqrt(1.0 - 1.0 / (m * m))
        Nz = (1 - e * e) / e ** 3 * (math.atanh(e) - e)
    else:
        e = math.sqrt(1.0 / (m * m) - 1.0)
        Nz = (1 + e * e) / e ** 3 * (e - math.atan(e))
    return Nz, 0.5 * (1.0 - Nz)


# --------------------------------------------------------------------------------------- uniformly magnetized bodies
def _root_monotone(f, df, lo: float, hi: float) -> float:
    """The root of an increasing function in [lo, hi] (f(lo) <= 0 <= f(hi)), Newton safeguarded by bisection."""
    x = 0.5 * (lo + hi)
    for _ in range(300):
        fx = f(x)
        if fx == 0:
            return x
        if fx < 0:
            lo = x
        else:
            hi = x
        d = df(x)
        if d > 0 and abs(fx / d) <= 2 * np.finfo(float).eps * abs(x):
            return x - fx / d
        xn = x - fx / d if d > 0 else 0.5 * (lo + hi)
        if not (lo < xn < hi):
            xn = 0.5 * (lo + hi)
        if hi - lo <= 2 * np.finfo(float).eps * abs(hi):
            return xn
        x = xn
    return x


def ellipsoid_axial(law: Law, N: float, B0: float) -> dict:
    """Interior state of a uniformly magnetized ellipsoid in a uniform field B0 along a principal axis.

    Solves mu0 (1 - N) H(B) + N B = B0 for B (the sign of B0 carries over), which follows from H_in = H0 - N M and
    B_in = mu0 (H_in + M) with H0 = B0 / mu0. Returns B, H, M = B/mu0 - H (A/m)."""
    if not 0 <= N <= 1:
        raise ValueError("N must lie in [0, 1]")
    s, B0a = (1.0 if B0 >= 0 else -1.0), abs(float(B0))
    if B0a == 0:
        return {"B_T": 0.0, "H_A_per_m": 0.0, "M_A_per_m": 0.0}
    if N == 0:  # a needle along the field: H_in = H0
        B = float(law.B_of_H(np.array(B0a / MU0)))
    else:
        f = lambda B: MU0 * (1 - N) * float(law.H(np.array(B))) + N * B - B0a
        df = lambda B: MU0 * (1 - N) * float(law.dHdB(np.array(B))) + N
        B = _root_monotone(f, df, 0.0, B0a / N)
    H = float(law.H(np.array(B)))
    return {"B_T": s * B, "H_A_per_m": s * H, "M_A_per_m": s * (B / MU0 - H)}


def spheroid_oblique(law: Law, N_axis: float, N_perp: float, B0: float, angle_rad: float) -> dict:
    """Interior state of a uniformly magnetized spheroid in a uniform field of magnitude B0 at angle_rad from its axis.

    In the plane of the axis and the field, with components (perp, axis), the interior B solves
    mu0 (1 - N_i) H_i + N_i B_i = B0_i, H = (H(|B|)/|B|) B. Divided by (1 - N_i) these are the gradient of the strictly
    convex f(B) = mu0 w(|B|) + sum_i [N_i B_i^2 / 2 - B0_i B_i] / (1 - N_i), whose minimum is found by Newton's
    method with a backtracking line search. Returns B, H and M as (perp, axis) pairs and the residual of the two
    equations relative to |B0|."""
    N = np.array([N_perp, N_axis], dtype=float)
    if np.any(N >= 1) or np.any(N < 0):
        raise ValueError("demagnetizing factors must lie in [0, 1)")
    b0 = float(B0) * np.array([math.sin(angle_rad), math.cos(angle_rad)])
    D, c = N / (1 - N), b0 / (1 - N)

    def fun(B):
        b = math.hypot(*B)
        return MU0 * float(law.w(np.array(b))) + 0.5 * float(D @ (B * B)) - float(c @ B)

    def grad(B):
        b = math.hypot(*B)
        return MU0 * float(law.nu_secant(np.array(b))) * B + D * B - c

    def hess(B):
        b = math.hypot(*B)
        nus = float(law.nu_secant(np.array(b)))
        nud = float(law.dHdB(np.array(b)))
        u = B / b if b > 0 else np.zeros(2)
        return MU0 * (nus * np.eye(2) + (nud - nus) * np.outer(u, u)) + np.diag(D)

    # start from the linear solution at the initial permeability
    nu_i = float(law.dHdB(np.array(0.0)))
    B = b0 / (N + (1 - N) * MU0 * nu_i)
    for _ in range(200):
        g = grad(B)
        if np.linalg.norm(g) <= 1e-15 * np.linalg.norm(c):
            break
        p = -np.linalg.solve(hess(B), g)
        t, f0, slope = 1.0, fun(B), float(g @ p)
        while fun(B + t * p) > f0 + 1e-4 * t * slope + 1e-15 * abs(f0) and t > 1e-12:
            t *= 0.5
        Bn = B + t * p
        if np.linalg.norm(Bn - B) <= 1e-16 * np.linalg.norm(Bn):
            B = Bn
            break
        B = Bn
    b = math.hypot(*B)
    H = float(law.nu_secant(np.array(b))) * B
    res = MU0 * (1 - N) * H + N * B - b0
    return {"B_T": B.tolist(), "H_A_per_m": H.tolist(), "M_A_per_m": (B / MU0 - H).tolist(),
            "B_magnitude_T": b, "angle_from_axis_deg": math.degrees(math.atan2(B[0], B[1])),
            "relative_residual": float(np.linalg.norm(res) / abs(B0))}


def sphere_field(law: Law, radius: float, B0: float, rho, z) -> tuple[np.ndarray, np.ndarray]:
    """Total (B_rho, B_z) of a sphere of the law, centred at the origin, in a uniform field B0 along z.

    Inside: the uniform interior field of `ellipsoid_axial` with N = 1/3. Outside: B0 plus the dipole field of
    m = (4 pi / 3) radius^3 M along z."""
    rho, z = np.asarray(rho, dtype=float), np.asarray(z, dtype=float)
    st = ellipsoid_axial(law, 1.0 / 3.0, B0)
    m = 4.0 * math.pi / 3.0 * radius ** 3 * st["M_A_per_m"]
    r = np.hypot(rho, z)
    rs = np.where(r > 0, r, 1.0)
    # dipole: B = mu0 m / (4 pi r^3) (3 (m^.r^) r^ - m^)
    k = MU0 * m / (4 * math.pi * rs ** 3)
    ct = z / rs
    Br_out = k * 3 * ct * rho / rs
    Bz_out = B0 + k * (3 * ct * z / rs - 1)
    inside = r < radius
    return np.where(inside, 0.0, Br_out), np.where(inside, st["B_T"], Bz_out)


# ------------------------------------------------------------------------------------------ linear shells
def linear_shell_shielding(mu_r: float, a: float, b: float) -> float:
    """B_in / B0 of a linear spherical shell (inner radius a, outer b) in a uniform field (Jackson, problem 5.12)."""
    return 9.0 * mu_r / ((2 * mu_r + 1) * (mu_r + 2) - 2 * (a / b) ** 3 * (mu_r - 1) ** 2)


def linear_shell_multipole(mu_r: float, a: float, b: float, l: int) -> dict:
    """Response of a linear spherical shell to the axisymmetric harmonic background of order l.

    Total scalar potential psi (H = -grad psi), with the background psi_bg = G r^l P_l:
      r < a:     A r^l P_l
      a < r < b: (C r^l + D r^-(l+1)) P_l         (permeability mu_r mu0)
      r > b:     (G r^l + E r^-(l+1)) P_l
    Continuity of psi and of mu d(psi)/dr at r = a and r = b give four equations for A, C, D, E.
    Returns `transmission` = A/G (the cavity's multipole over the background's; for l = 1 this is B_in/B0) and
    `reaction` = E / (G b^(2l+1)) (the exterior reaction's potential at r = b over the background's).
    With a = 0 (solid sphere) the cavity is absent and `transmission` is C/G, the interior coefficient."""
    l = int(l)
    if l < 1:
        raise ValueError("l >= 1")
    G = 1.0
    if a == 0:
        # C b^l = G b^l + E b^-(l+1);  mu_r l C b^(l-1) = l G b^(l-1) - (l+1) E b^-(l+2)
        M = np.array([[b ** l, -b ** (-(l + 1))],
                      [mu_r * l * b ** (l - 1), (l + 1) * b ** (-(l + 2))]], dtype=float)
        rhs = np.array([G * b ** l, l * G * b ** (l - 1)])
        C, E = np.linalg.solve(M, rhs)
        return {"transmission": C / G, "reaction": E / (G * b ** (2 * l + 1))}
    # unknowns x = (A, C, D, E)
    M = np.array([
        [a ** l, -a ** l, -a ** (-(l + 1)), 0.0],
        [l * a ** (l - 1), -mu_r * l * a ** (l - 1), mu_r * (l + 1) * a ** (-(l + 2)), 0.0],
        [0.0, b ** l, b ** (-(l + 1)), -b ** (-(l + 1))],
        [0.0, mu_r * l * b ** (l - 1), -mu_r * (l + 1) * b ** (-(l + 2)), (l + 1) * b ** (-(l + 2))],
    ], dtype=float)
    rhs = np.array([0.0, 0.0, G * b ** l, l * G * b ** (l - 1)])
    A, C, D, E = np.linalg.solve(M, rhs)
    return {"transmission": A / G, "reaction": E / (G * b ** (2 * l + 1)), "shell_C": C / G, "shell_D": D / G}


# ------------------------------------------------------------------------------------------ backgrounds
def legendre(lmax: int, x):
    """P_0..P_lmax at x and their derivatives dP_l/dx (three-term recurrences); arrays of shape (lmax+1,) + x.shape."""
    x = np.asarray(x, dtype=float)
    P = np.zeros((lmax + 1,) + x.shape)
    dP = np.zeros_like(P)
    P[0] = 1.0
    if lmax >= 1:
        P[1] = x
        dP[1] = 1.0
    for l in range(1, lmax):
        P[l + 1] = ((2 * l + 1) * x * P[l] - l * P[l - 1]) / (l + 1)
        dP[l + 1] = dP[l - 1] + (2 * l + 1) * P[l]
    return P, dP


@dataclass
class Background:
    """An axisymmetric harmonic background B_bg = sum_l beta_l grad(r^l P_l(cos theta)), beta_l in T / m^(l-1).

    Its magnetic scalar potential is psi_bg = -(1/mu0) sum_l beta_l r^l P_l (H_bg = -grad psi_bg). beta_1 is a
    uniform B_z; beta_2 = (dB_z/dz)/2 at the origin, with B = beta_2 (-rho, 2 z); beta_3 gives
    B = beta_3 (-3 z rho, 3 z^2 - 3 rho^2 / 2)."""

    beta: dict = field(default_factory=dict)

    @classmethod
    def uniform(cls, B0: float) -> "Background":
        return cls({1: float(B0)})

    @classmethod
    def gradient(cls, B0: float, dBz_dz: float) -> "Background":
        """B_z = B0 + g z on the axis, B_rho = -g rho / 2 (the axisymmetric quadrupole plus a uniform field)."""
        return cls({1: float(B0), 2: 0.5 * float(dBz_dz)})

    @property
    def lmax(self) -> int:
        return max(self.beta) if self.beta else 0

    def spherical(self, r, theta):
        """(H_r, H_theta) in A/m at spherical (r, theta)."""
        r, theta = np.asarray(r, dtype=float), np.asarray(theta, dtype=float)
        L = self.lmax
        P, dP = legendre(max(L, 1), np.cos(theta))
        Hr = np.zeros(np.broadcast(r, theta).shape)
        Ht = np.zeros_like(Hr)
        st = np.sin(theta)
        for l, b in self.beta.items():
            rl1 = r ** (l - 1)
            Hr = Hr + b * l * rl1 * P[l]
            Ht = Ht - b * rl1 * st * dP[l]
        return Hr / MU0, Ht / MU0

    def B(self, rho, z):
        """(B_rho, B_z) in T at cylindrical (rho, z)."""
        rho, z = np.asarray(rho, dtype=float), np.asarray(z, dtype=float)
        r = np.hypot(rho, z)
        th = np.arctan2(rho, z)
        Hr, Ht = self.spherical(r, th)
        return MU0 * (Hr * np.sin(th) + Ht * np.cos(th)), MU0 * (Hr * np.cos(th) - Ht * np.sin(th))

    def psi(self, r, theta):
        """Scalar potential psi_bg (A) at spherical (r, theta)."""
        r, theta = np.asarray(r, dtype=float), np.asarray(theta, dtype=float)
        P, _ = legendre(max(self.lmax, 1), np.cos(theta))
        out = np.zeros(np.broadcast(r, theta).shape)
        for l, b in self.beta.items():
            out = out - b * r ** l * P[l] / MU0
        return out

    def grid(self, r_nodes, z_nodes, **extra) -> dict:
        """The background in the design format's `grid` form (row-major values, [iz * nr + ir]); r_nodes[0] = 0."""
        r_nodes = [float(x) for x in r_nodes]
        z_nodes = [float(x) for x in z_nodes]
        if r_nodes[0] != 0.0:
            raise ValueError("the grid's first r must be 0")
        R, Z = np.meshgrid(np.array(r_nodes), np.array(z_nodes))
        Br, Bz = self.B(R.ravel(), Z.ravel())
        out = {"type": "grid", "r": r_nodes, "z": z_nodes, "Br": [float(v) for v in Br],
               "Bz_grid": [float(v) for v in Bz], "scale": 1.0, "interpolation": "hermite",
               "source": "axisymmetric harmonic multipoles: B = sum_l beta_l grad(r^l P_l(cos theta))",
               "notes": "beta_l (T/m^(l-1)): " + ", ".join(f"{l}: {b!r}" for l, b in sorted(self.beta.items()))}
        out.update(extra)
        return out


# ------------------------------------------------------------------------------------------ report
def closed_form_checks() -> dict:
    """Independently computed closed-form checks: the knee-law sphere (mu_r = 1000, B_sat = 2 T) and the oblique spheroid."""
    knee = KneeLaw(1000.0, 2.0)
    onset = (2 * knee.B_sat / knee.mu_r + knee.B_sat) / 3
    sphere = {f"{B0:.6g}": ellipsoid_axial(knee, 1.0 / 3.0, B0)["B_T"] for B0 in (0.3, onset, 0.7, 1.0, 3.0)}
    Nz, Nx = spheroid_demagnetizing_factors(2.0)
    sph = spheroid_oblique(knee, Nz, Nx, 1.0, math.radians(30.0))
    return {"sphere_onset_B0_T": onset, "sphere_B_in_T": sphere, "spheroid_N_axis": Nz, "spheroid_N_perp": Nx,
            "spheroid_c_over_a_2_B0_1T_30deg_B_T": sph["B_T"], "spheroid_relative_residual": sph["relative_residual"]}


if __name__ == "__main__":
    import json
    print(json.dumps(closed_form_checks(), indent=1))
    for mu_r, a, b in ((10, 0.9, 1.0), (1000, 0.99, 1.0), (5e4, 0.5, 1.0)):
        print(f"linear shell mu_r={mu_r:g} a/b={a / b:g}: B_in/B0 closed form {linear_shell_shielding(mu_r, a, b):.12e}"
              f", multipole l=1 {linear_shell_multipole(mu_r, a, b, 1)['transmission']:.12e}")
