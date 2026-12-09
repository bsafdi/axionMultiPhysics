"""Closed forms for the force on an ideal (Meissner) superconducting sphere, B.n = 0 on its surface.

Outside the sphere the field is B = -grad Phi.  Expand the applied potential about the sphere's centre,
Phi_ext = sum_l A_l r^l P_l(cos theta) (axisymmetric), valid inside the nearest source.  B_r = 0 at r = R adds the
response Phi_ind = sum_l A_l l/(l+1) R^(2l+1) r^-(l+1) P_l(cos theta).

- Uniform gradient, B = (B0 + G z) e_z - (G rho / 2) e_rho: A_1 = -B0, A_2 = -G/2.  On the surface
  B_theta = -sin(theta) (3/2 B0 + 5/2 G R cos(theta)), and the magnetic pressure integral
  F_z = -(1/2 mu0) oint B_theta^2 n_z dA = -(2 pi R^3/mu0) B0 G, exactly (only the l = 1, 2 cross term survives).
  It equals the point-dipole force (m.grad)B with m = -(2 pi R^3/mu0) B: a field linear in the coordinates carries
  no correction from the higher moments.
- A coaxial current loop (radius a, at height z0 above the centre, current I): B_z on the axis is
  mu0 I a^2 / (2 d^3) sum_n C_n^(3/2)(cos alpha) (z/d)^n with d^2 = a^2 + z0^2, cos alpha = z0/d (the generating
  function of the Gegenbauer polynomials), so A_l = -b_(l-1)/l from its Taylor coefficients b_n.  The force on
  the sphere is minus the force of the response field on the loop: F_z = 2 pi a I B_rho,ind(a, z0).  For a winding
  of finite cross-section the response of the whole winding is summed first, then integrated over the winding.

The series form was checked against the direct pressure integral of the same series on the sphere (agreement to
1e-15) and against the point-dipole limit -(pi R^3/mu0) d(B^2)/dz (0.1 % for R/d = 0.056).
"""
from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_gegenbauer, eval_legendre

MU0 = 4e-7 * math.pi


def sphere_in_gradient_Fz(R: float, B0: float, G: float) -> float:
    """Axial force (N) on a superconducting sphere in B = (B0 + G z) e_z - (G rho/2) e_rho (centre at z = 0)."""
    return -(2 * math.pi * R**3 / MU0) * B0 * G


def sphere_in_linear_field(R: float, c, B0: float, G: float):
    """(F, torque about the origin) on a superconducting sphere centred at c in B = (B0 + G z) e_z - (G rho/2) e_rho.
    The field is linear in the coordinates, so only the induced dipole m = -(2 pi R^3/mu0) B(c) couples to it:
    F = -(pi R^3/mu0) grad |B|^2 at c, with |B|^2 = G^2 (x^2 + y^2)/4 + (B0 + G z)^2 (on the axis this is the
    closed form above). The pressure on a sphere is normal, so it passes through the centre: the torque about the
    origin is c x F."""
    x, y, z = (float(v) for v in c)
    k = -math.pi * R**3 / MU0
    F = [k * G * G * x / 2, k * G * G * y / 2, k * 2 * G * (B0 + G * z)]
    T = [y * F[2] - z * F[1], z * F[0] - x * F[2], x * F[1] - y * F[0]]
    return F, T


def gradient_grid(B0: float, G: float, r_max: float, z_min: float, z_max: float, step: float) -> dict:
    """The field B0 + G z as a `background` grid.  psi = r^2 (B0 + G z)/2 is bilinear in (r^2, z), so the bicubic
    Hermite interpolant of the engines reproduces it exactly, whatever the step."""
    r = [float(x) for x in np.arange(0.0, r_max + 0.5 * step, step)]
    z = [float(x) for x in np.arange(z_min, z_max + 0.5 * step, step)]
    Br, Bz = [], []
    for zz in z:
        for rr in r:
            Br.append(-0.5 * G * rr)
            Bz.append(B0 + G * zz)
    return {"type": "grid", "r": r, "z": z, "Br": Br, "Bz_grid": Bz, "interpolation": "hermite",
            "source": "B = (B0 + G z) e_z - (G r / 2) e_r", "notes": f"B0 = {B0} T, G = {G} T/m"}


def _potential_coefficients(loops, L, R):
    """a_l = A_l R^l (l < L): the summed applied potential of loops (a, z0, I) about the origin, scaled to the sphere
    (Phi_ext = sum_l a_l (r/R)^l P_l), so that no power of a length overflows for a source close to the sphere."""
    A = np.zeros(L)
    for a, z0, current in loops:
        d = math.hypot(a, z0)
        ca = z0 / d
        for l in range(1, L):
            b = MU0 * current * a * a / (2 * d**3) * eval_gegenbauer(l - 1, 1.5, ca) * R * (R / d) ** (l - 1)
            A[l] += -b / l
    return A


def _response_B(A, R, r, theta):
    """(B_r, B_theta) of the sphere's response at (r, theta), r > R: Phi_ind = sum_l a_l l/(l+1) (R/r)^(l+1) P_l."""
    c, s = math.cos(theta), math.sin(theta)
    Br = Bt = 0.0
    for l in range(1, len(A)):
        k = A[l] * l / (l + 1) * (R / r) ** (l + 1) / r
        Pl, Plm1 = eval_legendre(l, c), eval_legendre(l - 1, c)
        dPdc = l * (c * Pl - Plm1) / (c * c - 1.0)
        Br += k * (l + 1) * Pl
        Bt += k * s * dPdc
    return Br, Bt


def sphere_near_winding_Fz(R: float, r_range, z_range, ampere_turns: float, n: int = 12, L: int = 80) -> float:
    """Axial force (N) on a superconducting sphere (radius R, centre at the origin) from a coaxial azimuthal winding
    of rectangular cross-section r_range x z_range carrying ampere_turns uniformly (Gauss-Legendre n x n points)."""
    x, w = leggauss(n)
    (r0, r1), (z0, z1) = r_range, z_range
    J = ampere_turns / ((r1 - r0) * (z1 - z0))
    loops = []
    for xi, wi in zip(x, w):
        for yj, wj in zip(x, w):
            a = 0.5 * (r0 + r1) + 0.5 * (r1 - r0) * xi
            zc = 0.5 * (z0 + z1) + 0.5 * (z1 - z0) * yj
            loops.append((a, zc, J * wi * wj * 0.25 * (r1 - r0) * (z1 - z0)))
    if min(math.hypot(a, zc) for a, zc, _ in loops) <= R:
        raise ValueError("the winding must lie outside the sphere")
    A = _potential_coefficients(loops, L, R)
    F = 0.0
    for a, zc, current in loops:
        th = math.atan2(a, zc)
        Br, Bt = _response_B(A, R, math.hypot(a, zc), th)
        F += 2 * math.pi * a * current * (Br * math.sin(th) + Bt * math.cos(th))
    return F


def winding_axial_gradient(r_range, z_range, ampere_turns: float, n: int = 40) -> float:
    """dB_z/dz (T/m) at the origin of a coaxial azimuthal winding of rectangular cross-section r_range x z_range
    carrying ampere_turns uniformly: the on-axis field of a loop, mu0 I a^2 / (2 (a^2 + (z - z0)^2)^(3/2)),
    differentiated at z = 0 and averaged over the cross-section (Gauss-Legendre n x n points)."""
    x, w = leggauss(n)
    (r0, r1), (z0, z1) = r_range, z_range
    a = 0.5 * (r0 + r1) + 0.5 * (r1 - r0) * x
    zc = 0.5 * (z0 + z1) + 0.5 * (z1 - z0) * x
    A, Z = np.meshgrid(a, zc)
    g = 3 * MU0 * ampere_turns * A**2 * Z / (2 * (A**2 + Z**2) ** 2.5)
    return float((np.outer(w, w) * g).sum() / 4)


def sphere_near_winding_in_uniform_field_Fz(R: float, r_range, z_range, ampere_turns: float, B0: float,
                                             n: int = 12, L: int = 80) -> float:
    """Axial force (N) on the sphere of sphere_near_winding_Fz with a uniform field B0 e_z added. The force is a
    quadratic form in the applied potential's coefficients that couples A_l with A_(l+1) only, and a uniform field adds
    to A_1 alone, so the field adds the winding's force on the sphere's response to B0, which is the l = 1, 2 cross
    term of the uniform gradient case with G the winding's dB_z/dz at the centre: F_z = F_winding - (2 pi R^3/mu0) B0 G.
    Checked against the pressure integral of the combined series on the sphere (14779.8679 N for the winding of
    tests/test_superconductor_force.py and B0 = 1 T, agreement 3e-11)."""
    return (sphere_near_winding_Fz(R, r_range, z_range, ampere_turns, n=n, L=L)
            - (2 * math.pi * R**3 / MU0) * B0 * winding_axial_gradient(r_range, z_range, ampere_turns))
