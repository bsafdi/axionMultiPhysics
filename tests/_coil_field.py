"""Vacuum field of a thick azimuthal coil (rectangular cross-section, uniform current density), as an axisymmetric grid
background of the design format. Gauss-Legendre quadrature over the cross-section of the exact field of a circular
current loop (Jackson, Classical Electrodynamics, 3rd ed., section 5.5, in complete elliptic integrals). Independent
of the engines; used by tests/test_background_nonlinear_3d.py."""
from __future__ import annotations

import math

import numpy as np
from scipy import special

MU0 = 4e-7 * math.pi


def loop_field(a: float, z0: float, current: float, rho, z):
    """(B_rho, B_z) in T of a circular loop of radius a at height z0 carrying `current` (A), at (rho, z)."""
    rho, z = np.asarray(rho, float), np.asarray(z, float)
    dz = z - z0
    s2 = (a + rho) ** 2 + dz ** 2
    m = 4 * a * rho / s2
    K, E = special.ellipk(m), special.ellipe(m)
    d2 = (a - rho) ** 2 + dz ** 2
    c = MU0 * current / (2 * math.pi * np.sqrt(s2))
    Bz = c * (K + (a * a - rho * rho - dz * dz) / d2 * E)
    safe = np.where(rho > 0, rho, 1.0)
    Br = np.where(rho > 0, c * dz / safe * (-K + (a * a + rho * rho + dz * dz) / d2 * E), 0.0)
    return Br, Bz


def coil_field(r, zr, NI: float, rho, z, nr: int = 8, nz: int = 160):
    """(B_rho, B_z) of a coil of cross-section r[0] <= rho <= r[1], zr[0] <= z <= zr[1] with NI ampere-turns."""
    xr, wr = np.polynomial.legendre.leggauss(nr)
    xz, wz = np.polynomial.legendre.leggauss(nz)
    ar, war = 0.5 * (r[1] - r[0]) * xr + 0.5 * (r[1] + r[0]), 0.5 * wr
    az, waz = 0.5 * (zr[1] - zr[0]) * xz + 0.5 * (zr[1] + zr[0]), 0.5 * wz
    Br = np.zeros(np.broadcast(np.asarray(rho), np.asarray(z)).shape)
    Bz = np.zeros_like(Br)
    for a, wa in zip(ar, war):
        for z0, w0 in zip(az, waz):
            b1, b2 = loop_field(a, z0, NI * wa * w0, rho, z)
            Br += b1
            Bz += b2
    return Br, Bz


def coil_grid(coil: dict, grid: dict) -> dict:
    """The coil {"r", "z", "NI"} tabulated on grid {"r": [lo, hi, step], "z": [lo, hi, step]} (Hermite scheme)."""
    rn = np.round(np.arange(grid["r"][0], grid["r"][1] + 0.5 * grid["r"][2], grid["r"][2]), 12)
    zn = np.round(np.arange(grid["z"][0], grid["z"][1] + 0.5 * grid["z"][2], grid["z"][2]), 12)
    R, Z = np.meshgrid(rn, zn)
    Br, Bz = coil_field(coil["r"], coil["z"], coil["NI"], R.ravel(), Z.ravel())
    return {"type": "grid", "r": [float(x) for x in rn], "z": [float(x) for x in zn], "Br": [float(v) for v in Br],
            "Bz_grid": [float(v) for v in Bz], "scale": 1.0, "interpolation": "hermite",
            "source": "vacuum field of a thick azimuthal coil (Gauss quadrature of circular-loop fields)",
            "notes": f"coil r {coil['r']} m, z {coil['z']} m, NI {coil['NI']} A"}
