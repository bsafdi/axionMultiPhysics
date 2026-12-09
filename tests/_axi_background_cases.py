"""Designs, independent fields and measurements for the axisymmetric tests of a background field with a nonlinear
magnetic law (tests/test_background_nonlinear_axi.py).

The cases are the JSON files under tests/data/background_nonlinear_axi/, written before the first run; this module
only turns them into designs and measures the engine's results. The references are independent of the engine:

* the closed forms of benchmarks/nonlinear_magnetic_reference.py (laws, the ellipsoid in a uniform field, harmonic
  backgrounds and their tabulation in the design format's grid form);
* the record of benchmarks/nonlinear_shell_solver.py (a total-scalar-potential solver of a saturating shell);
* the vacuum field of a winding of rectangular cross-section with a uniform current density, summed here from the
  closed-form field of a circular loop (complete elliptic integrals; Jackson, Classical Electrodynamics, 3rd ed.,
  section 5.5; Smythe, Static and Dynamic Electricity, 7.10) by Gauss-Legendre quadrature over the cross-section.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import special

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests" / "data" / "background_nonlinear_axi"
sys.path.insert(0, str(ROOT / "benchmarks"))
import nonlinear_magnetic_reference as nmr  # noqa: E402

MU0 = nmr.MU0
R_AXIS = 1e-6  # "on the axis" sampling radius (point location can fail exactly on it)


def case(name: str) -> dict:
    return json.loads((CASES / f"{name}.json").read_text("utf-8"))


# ---------------------------------------------------------------------------------------------------- backgrounds
def harmonic_grid(beta: dict, r_nodes, z_nodes, interpolation: str = "hermite") -> dict:
    """The harmonic background sum_l beta_l grad(r^l P_l) in the grid form (benchmarks/nonlinear_magnetic_reference)."""
    bg = nmr.Background({int(k): float(v) for k, v in beta.items()})
    out = bg.grid(list(r_nodes), list(z_nodes))
    out["interpolation"] = interpolation
    return out


def sheared_grid(B0: float, k: float, r_nodes, z_nodes) -> dict:
    """B_r = 0, B_z = B0 + k r: divergence-free, with the uniform curl (curl B)_phi = -k (not a vacuum field)."""
    r_nodes, z_nodes = [float(x) for x in r_nodes], [float(x) for x in z_nodes]
    Bz = [B0 + k * r for _ in z_nodes for r in r_nodes]
    return {"type": "grid", "r": r_nodes, "z": z_nodes, "Br": [0.0] * len(Bz), "Bz_grid": Bz, "scale": 1.0,
            "interpolation": "hermite", "source": "B_z = B0 + k r (a field with a uniform curl)"}


def loop_field(a: float, z0: float, current: float, rho, z):
    """(B_rho, B_z) of a circular loop of radius a at height z0 carrying `current` (closed form, elliptic integrals)."""
    rho, z = np.asarray(rho, dtype=float), np.asarray(z, dtype=float)
    dz = z - z0
    s2 = (a + rho) ** 2 + dz ** 2
    d2 = (a - rho) ** 2 + dz ** 2
    m = np.clip(4.0 * a * rho / s2, 0.0, 1.0 - 1e-16)
    K, E = special.ellipk(m), special.ellipe(m)
    c = MU0 * current / (2.0 * math.pi)
    Bz = c / np.sqrt(s2) * (K + (a * a - rho * rho - dz * dz) / d2 * E)
    on_axis = rho < 1e-12
    rs = np.where(on_axis, 1.0, rho)
    Br = np.where(on_axis, 0.0, c * dz / (rs * np.sqrt(s2)) * (-K + (a * a + rho * rho + dz * dz) / d2 * E))
    return Br, Bz


def winding_field(r_range, z_range, ampere_turns: float, rho, z, n_r: int = 8, n_z: int = 160):
    """Vacuum (B_rho, B_z) of a winding of rectangular cross-section with a uniform current density (quadrature of
    loop fields). Accurate away from the cross-section; the grids of the tests use it where the field is smooth."""
    rho, z = np.asarray(rho, dtype=float), np.asarray(z, dtype=float)
    xr, wr = np.polynomial.legendre.leggauss(n_r)
    xz, wz = np.polynomial.legendre.leggauss(n_z)
    r0, r1 = r_range
    z0, z1 = z_range
    rq = 0.5 * (r1 - r0) * xr + 0.5 * (r1 + r0)
    zq = 0.5 * (z1 - z0) * xz + 0.5 * (z1 + z0)
    w = np.outer(wr, wz) * 0.25  # weights of the unit-sum rule over the cross-section (sum = 1)
    Br = np.zeros(rho.shape)
    Bz = np.zeros(rho.shape)
    for i, a in enumerate(rq):
        for j, zz in enumerate(zq):
            br, bz = loop_field(a, zz, ampere_turns * w[i, j], rho, z)
            Br += br
            Bz += bz
    return Br, Bz


def winding_grid(r_range, z_range, ampere_turns: float, spacing: float, half_width: float) -> dict:
    n = int(round(half_width / spacing))
    r_nodes = [spacing * i for i in range(n + 1)]
    z_nodes = [-half_width + spacing * i for i in range(2 * n + 1)]
    R, Z = np.meshgrid(np.array(r_nodes), np.array(z_nodes))
    Br, Bz = winding_field(r_range, z_range, ampere_turns, R.ravel(), Z.ravel())
    return {"type": "grid", "r": r_nodes, "z": z_nodes, "Br": [float(v) for v in Br], "Bz_grid": [float(v) for v in Bz],
            "scale": 1.0, "interpolation": "hermite",
            "source": "vacuum field of a winding of rectangular cross-section (loop fields, Gauss-Legendre)"}


# ---------------------------------------------------------------------------------------------------- designs
def sphere_design(material: str, B0: float, h: float) -> dict:
    c = case("sphere_uniform")
    d = copy.deepcopy(c["design"])
    d["regions"][0]["material"] = material
    d["regions"][0]["mesh_size"] = h
    d["regions"][0]["surface_size"] = h
    d["mesh"]["surface_size"] = h
    d["background"]["Bz"] = float(B0)
    return d


def sphere_reference(material: str, B0: float) -> dict:
    c = case("sphere_uniform")
    for row in c["reference"][material]:
        if abs(row["B0_T"] - B0) <= 1e-12 * max(1.0, abs(B0)):
            return row
    raise KeyError((material, B0))


def shell_design(which: str, h: float) -> dict:
    c = case("shell_gradient")
    v = c["variants"]["cases"][which]
    d = copy.deepcopy(c["design"])
    d["regions"][0]["material"] = v["material"]
    d["regions"][0]["mesh_size"] = h
    d["regions"][0]["surface_size"] = h
    d["regions"][1]["mesh_size"] = h
    d["mesh"]["surface_size"] = h
    bg = nmr.Background.gradient(v["B0_T"], v["dBz_dz_T_per_m"])
    d["background"] = bg.grid(c["grid"]["r_m"], c["grid"]["z_m"])
    return d


def _with_pickup(d: dict, c: dict, pickup: str) -> dict:
    p = c["pickups"][pickup]
    d["regions"] += copy.deepcopy(p["regions"])
    for key in ("superconductors", "pickup", "fullwave"):
        if key in p:
            d[key] = copy.deepcopy(p[key])
    d["name"] += "_" + pickup
    return d


def linear_limit_design(material: str, pickup: str) -> dict:
    c = case("linear_limit")
    d = copy.deepcopy(c["design"])
    d["regions"][0]["material"] = material
    d["background"] = harmonic_grid(c["grid"]["beta"], c["grid"]["r_m"], c["grid"]["z_m"])
    return _with_pickup(d, c, pickup)


def equivalent_designs(spacing: float, pickup: str) -> tuple[dict, dict]:
    """(A) the iron driven by the winding; (B) the same iron in the winding's vacuum field as a grid background.
    Both hold the region of the winding (vacuum in B), so that their meshes are the same."""
    c = case("equivalent_windings")
    w = c["winding"]
    a = _with_pickup(copy.deepcopy(c["design"]), c, pickup)
    a["name"] += "_winding"
    for g in a["regions"]:
        if g["name"] == w["region"]:
            g["material"] = w["material"]
            sh = g["shape"]["rect"]
    a["windings"] = [copy.deepcopy(w["winding"])]
    b = _with_pickup(copy.deepcopy(c["design"]), c, pickup)
    b["name"] += "_background"
    b["background"] = winding_grid(sh["r"], sh["z"], w["winding"]["ampere_turns"], spacing, c["grid"]["half_width_m"])
    return a, b


def finding_design(name: str, variant: str | None = None) -> dict:
    c = case("findings_and_refusals")["designs"][name]
    d = {k: copy.deepcopy(v) for k, v in c.items() if k != "expect"}
    r6 = [0.05 * i for i in range(13)]
    z6 = [-0.6 + 0.05 * i for i in range(25)]
    if name == "grid_edge":
        d["regions"][0]["material"] = variant
    elif name == "bilinear":
        d["regions"][0]["material"] = variant
        d["background"] = harmonic_grid({1: 0.5, 2: 0.4}, r6, z6, interpolation="bilinear")
    elif name == "not_curl_free":
        r2 = [0.02 * i for i in range(31)]
        z2 = [-0.6 + 0.02 * i for i in range(61)]
        d["background"] = sheared_grid(1.0, 2.0, r2, z2)
    elif name == "cancellation":
        beta = {1: 0.1, 2: 0.25} if variant == "gradient" else {1: 0.1}
        d["background"] = harmonic_grid(beta, r6, z6)
    return d


# ---------------------------------------------------------------------------------------------------- measurements
def sample(res, rho, z):
    s = res.sample([float(x) for x in rho], [float(x) for x in z])
    return np.asarray(s["Br"], dtype=float), np.asarray(s["Bz"], dtype=float)


def cavity_gamma(res, zmax: float = 0.4, n: int = 41, order: int = 9) -> np.ndarray:
    """gamma_1 .. gamma_order of the cavity's total field from B_z on the axis: B_z(0, z) = sum_l l gamma_l z^(l-1).

    A saturated shell's cavity field carries every order; nine terms on |z| <= a/2 keep the truncation bias of
    gamma_1 and gamma_2 below 1e-5 (measured on the reference solver's own field: five terms bias gamma_2 by 0.6 %)."""
    z = np.linspace(-zmax, zmax, n)
    _, Bz = sample(res, np.full(n, R_AXIS), z)
    V = np.vander(z, order, increasing=True)            # columns z^0 .. z^(order-1)
    c, *_ = np.linalg.lstsq(V, Bz, rcond=None)
    return np.array([c[l - 1] / l for l in range(1, order + 1)])


def background_A(background, rho, z, n: int = 24):
    """A_phi of a harmonic background: (1/rho) int_0^rho B_z(r', z) r' dr' (Gauss-Legendre, exact for polynomials)."""
    rho, z = np.asarray(rho, dtype=float), np.asarray(z, dtype=float)
    x, w = np.polynomial.legendre.leggauss(n)
    out = np.zeros(rho.shape)
    for xi, wi in zip(x, w):
        rp = 0.5 * rho * (xi + 1.0)
        _, bz = background.B(rp, z)
        out += 0.5 * wi * bz * rp
    return out  # (1/rho) * (rho/2 sum w B_z r') * rho / rho


def dipole_moment(res, background, rs: float = 1.2, n: int = 64) -> float:
    """m_z of the reaction (A m^2) from its vector potential on the sphere r = rs: outside the body
    A_phi,reaction = sum_l a_l r^-(l+1) P_l^1(cos theta) with the dipole term mu0 m sin(theta) / (4 pi r^2), so
    m = (3 pi rs^2 / mu0) int_-1^1 A_phi,reaction sin(theta) d(cos theta). The potential converges an order faster
    than the field."""
    x, w = np.polynomial.legendre.leggauss(n)           # x = cos(theta)
    th = np.arccos(x)
    rho, z = rs * np.sin(th), rs * x
    s = res.sample([float(v) for v in rho], [float(v) for v in z])
    A = np.asarray(s["psi"], dtype=float) / rho
    A_reac = A - background_A(background, rho, z)
    return 3.0 * math.pi * rs ** 2 / MU0 * float(np.sum(w * A_reac * np.sin(th)))
