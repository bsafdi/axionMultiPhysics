"""Designs of the tests of general background fields and of the pickup flux with an exterior term
(tests/test_background_general_*.py). Geometry in metres, fields in tesla.

The pickup is a thin superconducting ring (square cross-section 2w x 2w on the mid-radius b, w/b = 0.1) with an ideal
slit (`azimuthal_slit`: no net static current) and the azimuthal readout; a ring whose axis is not z carries a
superconductor `axis`, so that its loop has an exact geometric cut. Its total moment per ampere, measured on main
through Psi, is 0.954 pi b^2 (a finite-section effect, the same on two meshes): the filamentary references of
tests/reference/background_sources_reference.py hold to about 5 % for it.

Every design builder returns a fresh dict. Nothing here calls the engine.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "reference"))
sys.path.insert(0, str(ROOT / "tests"))
import background_sources_reference as ref  # noqa: E402
import _coil_field  # noqa: E402

MU0 = ref.MU0
B0 = 1.0          # T, the uniform fields
RING_B = 0.08     # m, the pickup ring's mid-radius
RING_W = 0.008    # m, half the side of its square cross-section
D_AXIS = 0.15     # m, the distance between the magnet's axis and the ring's centre in the shifted designs
R1 = 0.3          # m, the domain radius of the pickup designs
MESH = {"order": 2, "size": 0.06, "surface_size": 0.008}

# the rigid motion of T5: rotation Q (about (1, 2, 3) by 50 degrees) and a shift s that brings the ring near the
# domain centre (D0 has it at (0, D_AXIS, 0))
Q5 = ref.rotation([1.0, 2.0, 3.0], 50.0)
DELTA5 = np.array([0.02, -0.01, 0.015])

# T6, T7(ii), T10: a tilted loop source off the pickup's axis, its wire 0.35 to 0.61 m from the domain centre; the
# pickup ring off the centre and tilted, so that the exterior term has degrees >= 2 (filamentary estimate at
# R1 = 0.28 m: E = 0.37 of Psi, degrees >= 2 = 0.12 of Psi; t6_filament_reference)
SRC = {"center": [0.401, 0.009, -0.252], "axis": [0.794, -0.471, 0.385], "radius": 0.147, "ampere_turns": 2.0e4}
T6_RING_CENTER = [0.065, 0.043, -0.001]
T6_RING_AXIS = [-0.875, -0.172, -0.453]
SRC_WIRE_HALF = 0.006     # the meshed winding's half side (square cross-section), w/a = 0.04
# source outside, outside, inside the domain sphere (wire >= 0.1 R1 from it each time). The third radius is 0.90, not
# the meshed design's 0.70: T10's strength rule needs |E(0.28) - E(third)| >= 30 PSI_MESH = 0.30 of Psi; the filament
# gives E = 0.374, 0.094, 0.041 of Psi at 0.28, 0.70, 0.90 (0.28 apart at 0.70, measured 0.281 in the engine: short)
R1_T10 = (0.28, 0.31, 0.90)
R1_MESHED = 0.70          # the meshed-winding design's domain (it must contain the winding)

# T13: a domain sphere centred off the z axis and off the origin. A document cannot ask for one (the generated 3D mesh
# is centred at the origin, mesher_input_3d.cpp; mesh.file and mesh.domain_solid require fullwave.rf_only, which has
# no static solve), so the test injects the centre into the mesher's input through a wrapper of the mesher
# (`mesher_wrapper`); the engine reads the centre from the mesher's info file, as for any mesh. The mesher writes the
# centre into a gmsh MathEval expression as "(x-%g)", which a negative component turns into "x--0.04", an invalid
# expression (measured: the mesher aborts); the centre below has non-negative components.
T13_CENTER = np.array([0.05, 0.15, 0.04])   # non-negative components: see the note below


def v(x) -> list:
    return [float(t) for t in np.asarray(x, float)]


# ------------------------------------------------------------------------------------------------ building blocks
def ring_region(name: str, center, axis, b: float = RING_B, w: float = RING_W) -> dict:
    return {"name": name, "material": "superconductor",
            "solid": {"revolve": {"profile": {"rect": {"r": [b - w, b + w], "z": [-w, w]}},
                                  "center": v(center), "axis": v(ref.unit(axis))}}}


def ring_superconductor(name: str, center, axis) -> dict:
    return {"body": name, "azimuthal_slit": True, "axis": {"origin": v(center), "direction": v(ref.unit(axis))}}


def pickup_design(name: str, ring_center, ring_axis, background: dict | None, domain_radius: float = R1,
                  mesh: dict | None = None, extra_regions: list | None = None) -> dict:
    """A 3D design: the slit pickup ring (and `extra_regions`) in `background`."""
    d = {"schema": "axionmultiphysics.design/1", "name": name, "symmetry": "3d",
         "regions": [ring_region("ring", ring_center, ring_axis)] + copy.deepcopy(extra_regions or []),
         "superconductors": [ring_superconductor("ring", ring_center, ring_axis)],
         "pickup": {"type": "azimuthal", "conductor": "ring"},
         "mesh": {**(mesh or MESH), "domain_radius": domain_radius}}
    if background is not None:
        d["background"] = copy.deepcopy(background)
    return d


def filament(ring_center, ring_axis) -> ref.Loop:
    """The pickup ring's filamentary model (unit current)."""
    return ref.Loop(ring_center, ring_axis, RING_B, 1.0)


# ------------------------------------------------------------------------------------------------ backgrounds
def coil_rz_grid() -> dict:
    """An (r, z) grid of the vacuum field of a thick coil (r 0.8-0.9 m, z +-0.6 m, 2e5 ampere-turns) about the z axis,
    covering r <= 0.6 m, |z| <= 0.45 m (a ball of radius 0.3 m about any point within 0.3 m of the axis and 0.15 m
    of z = 0), with the coil outside it: smooth."""
    return _coil_field.coil_grid({"r": [0.8, 0.9], "z": [-0.6, 0.6], "NI": 2.0e5},
                                 {"r": [0.0, 0.6, 0.02], "z": [-0.45, 0.45, 0.02]})


def coil_rz_field(points) -> tuple[np.ndarray, np.ndarray]:
    """(B, A) of coil_rz_grid's coil at points, in its own frame (z axis through the origin), by quadrature of loops."""
    P = np.atleast_2d(np.asarray(points, float))
    B = np.zeros_like(P)
    A = np.zeros_like(P)
    xr, wr = np.polynomial.legendre.leggauss(8)
    xz, wz = np.polynomial.legendre.leggauss(160)
    for a, wa in zip(0.85 + 0.05 * xr, 0.5 * wr):
        for z0, w0 in zip(0.6 * xz, 0.5 * wz):
            lp = ref.Loop([0.0, 0.0, z0], [0.0, 0.0, 1.0], a, 2.0e5 * wa * w0)
            b, aa = lp.field_textbook(P)
            B += b
            A += aa
    return B, A


LOOP_D0 = {"center": [0.0, 0.0, 0.55], "axis": [0.0, 0.0, 1.0], "radius": 0.4, "ampere_turns": 3.0e5}


def loop_block(src: dict, **extra) -> dict:
    return {"type": "loop", "center": v(src["center"]), "axis": v(src["axis"]), "radius": float(src["radius"]),
            "ampere_turns": float(src["ampere_turns"]), **extra}


def moved(kind: str, Q: np.ndarray, s) -> dict:
    """The background of T5's D1 for `kind` (uniform, grid, loop): D0's magnet moved rigidly by x -> Q x + s."""
    s = np.asarray(s, float)
    ez = Q @ np.array([0.0, 0.0, 1.0])
    if kind == "uniform":
        return {"type": "uniform", "B": v(B0 * ez), "center": v(s)}
    if kind == "grid":
        g = coil_rz_grid()
        g.update(center=v(s), axis=v(ez))
        return g
    if kind == "loop":
        return loop_block({"center": Q @ np.asarray(LOOP_D0["center"]) + s, "axis": ez, "radius": LOOP_D0["radius"],
                           "ampere_turns": LOOP_D0["ampere_turns"]})
    raise ValueError(kind)


def d0_background(kind: str) -> dict:
    if kind == "uniform":
        return {"type": "uniform", "Bz": B0}
    if kind == "grid":
        return coil_rz_grid()
    if kind == "loop":
        return loop_block(LOOP_D0)
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ T5, T7, T13
P0 = np.array([0.0, D_AXIS, 0.0])   # D0: the ring's centre
N0 = np.array([1.0, 0.0, 0.0])      # D0: the ring's axis (normal to the magnet's axis and to the offset)


def t5_d0(kind: str, mesh: dict | None = None) -> dict:
    """D0: the ring at (0, d, 0) about x, the magnet's axis the z axis through the domain centre (exterior term 0)."""
    return pickup_design(f"t5_d0_{kind}", P0, N0, d0_background(kind), mesh=mesh)


def t5_shift(Q: np.ndarray = Q5, delta=DELTA5) -> np.ndarray:
    return -(Q @ P0) + np.asarray(delta, float)


def t5_d1(kind: str, Q: np.ndarray = Q5, delta=DELTA5, mesh: dict | None = None) -> dict:
    """D1: D0 moved by x -> Q x + s (design and magnet together); the domain sphere stays centred at the origin, so
    the magnet's axis misses it by about d and the exterior term is about 1/3 of Psi for the uniform field."""
    s = t5_shift(Q, delta)
    return pickup_design(f"t5_d1_{kind}", Q @ P0 + s, Q @ N0, moved(kind, Q, s), mesh=mesh)


Q_T7 = ref.rotation([0.0, 1.0, 0.0], -90.0)   # maps x to z: the ring about z at the origin


def t7_uniform(mesh: dict | None = None) -> dict:
    """T7 (i): the ring about z at the domain centre, a uniform field -B0 e_x whose magnet axis passes at d from it
    (through (0, -d, 0)): Psi = mu0 m . c with c = B x (c - p)/2 the constant part; E = Psi/3 (design 5.2)."""
    return t5_d1("uniform", Q_T7, [0.0, 0.0, 0.0], mesh=mesh)


def t7_uniform_reference() -> dict:
    """The filamentary reference of T7 (i) and its parts (Psi_SI per ampere, before orientation)."""
    s = t5_shift(Q_T7, [0.0, 0.0, 0.0])
    pick = filament(Q_T7 @ P0 + s, Q_T7 @ N0)
    return ref.uniform_shift_parts(B0 * (Q_T7 @ np.array([0.0, 0.0, 1.0])), s, pick, [0.0, 0.0, 0.0])


def t13_parts(center=T13_CENTER) -> dict:
    """T13: D0 (uniform) with the domain sphere centred at c. A = A_c + k, A_c = B0 e_z x (x - c)/2 azimuthal about
    the line through c (no exterior part), k = B0 e_z x c / 2 constant: the ball holds two thirds of mu0 m . k and E
    the last third. Returns Psi / Psi(D0) without E (main's form) and the fraction E / Psi."""
    k = 0.5 * np.cross([0.0, 0.0, B0], center)
    total = float(N0 @ (0.5 * np.cross([0.0, 0.0, B0], P0)))
    E = float(N0 @ k) / 3.0
    return {"without_exterior": (total - E) / total, "fraction": E / total}


# ------------------------------------------------------------------------------------------------ T6, T7(ii), T10
def src_loop() -> ref.Loop:
    return ref.Loop(SRC["center"], SRC["axis"], SRC["radius"], SRC["ampere_turns"])


def t6_analytic(domain_radius: float = R1_T10[0], mesh: dict | None = None) -> dict:
    """The tilted ring off the centre in the field of the tilted, off-axis loop SRC."""
    return pickup_design(f"t6_analytic_R{domain_radius:g}", T6_RING_CENTER, T6_RING_AXIS, loop_block(SRC),
                         domain_radius=domain_radius, mesh=mesh)


def t6_meshed(mesh: dict | None = None) -> dict:
    """The same ring with SRC as a meshed azimuthal winding of square cross-section 2 x SRC_WIRE_HALF on the loop's
    radius (same ampere-turns, right-handed about its axis), no background: its Psi is the all-space integral of
    A_lab . B_pick, the reference for the exterior term with all degrees."""
    h = SRC_WIRE_HALF
    a = SRC["radius"]
    coil = {"name": "coil", "material": "winding",
            "solid": {"revolve": {"profile": {"rect": {"r": [a - h, a + h], "z": [-h, h]}},
                                  "center": v(SRC["center"]), "axis": v(ref.unit(SRC["axis"]))}}}
    d = pickup_design("t6_meshed", T6_RING_CENTER, T6_RING_AXIS, None, domain_radius=R1_MESHED, mesh=mesh,
                      extra_regions=[coil])
    d["windings"] = [{"name": "src", "region": "coil", "type": "azimuthal", "ampere_turns": SRC["ampere_turns"],
                      "axis": {"origin": v(SRC["center"]), "direction": v(ref.unit(SRC["axis"]))}}]
    return d


def t6_filament_reference() -> dict:
    """Filamentary pickup in SRC's field: the total (flux of A through the disc), E at each radius of T10 and its
    fraction, and the degree-2-and-above part of E (Psi_SI per ampere)."""
    pick = filament(T6_RING_CENTER, T6_RING_AXIS)
    src = src_loop()
    A = lambda P: src.field_textbook(P)[1]  # noqa: E731
    total = ref.disc_flux(A, pick)
    out = {"total": total, "radii": {}}
    for R in R1_T10:
        by = ref.exterior_series(A, ref.pickup_field(pick), [0, 0, 0], R, 16)
        out["radii"][R] = {"E": float(np.sum(by)), "fraction": float(np.sum(by)) / total,
                           "l_ge_2_over_total": float(np.sum(by[2:])) / total,
                           "wire_gap_over_R1": wire_gap(src, R) / R}
    return out


def wire_gap(lp: ref.Loop, R: float, center=(0.0, 0.0, 0.0)) -> float:
    """The smallest distance between the loop's wire and the sphere |x - center| = R."""
    p = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    W = lp.c + lp.a * (np.outer(np.cos(p), lp.e1) + np.outer(np.sin(p), lp.e2))
    return float(np.min(np.abs(np.linalg.norm(W - np.asarray(center, float), axis=1) - R)))


# ------------------------------------------------------------------------------------------------ grid_A blocks
def grid_A_of(fn, half: float, h: float, center=(0.0, 0.0, 0.0), **extra) -> dict:
    """A grid_A block sampling fn (points -> A (n, 3)) on a uniform box of half-width `half` about `center`, spacing
    h (the box is padded to a whole number of cells)."""
    n = int(math.ceil(half / h - 1e-9))
    c = np.asarray(center, float)
    xs = [c[0] + h * i for i in range(-n, n + 1)]
    ys = [c[1] + h * i for i in range(-n, n + 1)]
    zs = [c[2] + h * i for i in range(-n, n + 1)]
    g = ref.GridA.sample(fn, np.array(xs), np.array(ys), np.array(zs))
    return g.block(**extra)


SRC9 = {"center": [0.1, -0.2, 0.75], "axis": [0.2, 0.1, 1.0], "radius": 0.45, "ampere_turns": 3.0e5}


def src9_A(P) -> np.ndarray:
    """The free-space A of T9's source, a loop whose wire stays more than 0.5 m from the domain centre."""
    return ref.Loop(SRC9["center"], SRC9["axis"], SRC9["radius"], SRC9["ampere_turns"]).field_textbook(P)[1]


def bump_gradient(center, radius: float, amplitude: float):
    """grad chi of the C^3 bump chi = amplitude (1 - |x - c|^2/radius^2)^4 (zero outside the ball |x - c| < radius)."""
    c = np.asarray(center, float)

    def g(P):
        d = np.atleast_2d(P) - c
        q = 1 - np.einsum("ij,ij->i", d, d) / radius ** 2
        f = np.where(q > 0, -8 * amplitude * q ** 3 / radius ** 2, 0.0)
        return f[:, None] * d

    return g


def quadratic_harmonic_gradient(k: float):
    """grad chi of chi = k (x z + y z - x y) (harmonic: traceless): (k (z - y), k (z - x), k (x + y))."""
    def g(P):
        P = np.atleast_2d(P)
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        return k * np.stack([z - y, z - x, x + y], -1)

    return g


T9_RING_CENTER = np.array([0.06, -0.05, 0.04])   # off the domain centre: the pickup has moments of degree 2 about it
T9_RING_AXIS = np.array([0.2, 0.3, 1.0])
T9_C = np.array([3.0e-3, -2.0e-3, 4.0e-3])        # T m: the constant of "A + c . x" (grad (c . x) = c)
T9_K = 0.02                                      # T: the quadratic harmonic chi's scale


def t9_design(variant: str, h: float = 0.0375, mesh: dict | None = None) -> dict:
    """T9: the ring off the centre in SRC's field given as grid_A (free space) over the domain sphere; variants:
    base, bump (a gradient supported inside the ball), linear (+ c), quadratic (+ grad of a harmonic quadratic)."""
    fns = {"base": src9_A,
           "bump": lambda P: src9_A(P) + bump_gradient([0.03, 0.02, -0.05], 0.2, 2.0e-3)(P),
           "linear": lambda P: src9_A(P) + T9_C,
           "quadratic": lambda P: src9_A(P) + quadratic_harmonic_gradient(T9_K)(P)}
    blk = grid_A_of(fns[variant], R1 + 0.02, h, gauge="free_space")
    return pickup_design(f"t9_{variant}", T9_RING_CENTER, T9_RING_AXIS, blk, mesh=mesh)


def t9_expected_changes() -> dict:
    """Psi_SI changes of the filamentary pickup: linear: mu0 m . c; quadratic: mu0 int_disc grad chi . n dS."""
    pick = filament(T9_RING_CENTER, T9_RING_AXIS)
    lin = MU0 * float(pick.moment() @ T9_C)
    quad = ref.disc_flux(quadratic_harmonic_gradient(T9_K), pick)
    return {"linear": lin, "quadratic": quad}


def shielded(design: dict, inner: float = 0.13, outer: float = 0.15) -> dict:
    """The design with a closed superconducting spherical shell about the pickup ring's centre (the readout shielded:
    B_pick . n = 0 on its inner surface)."""
    d = copy.deepcopy(design)
    c = d["superconductors"][0]["axis"]["origin"]
    d["regions"].append({"name": "shield", "material": "superconductor",
                         "solid": {"difference": [{"sphere": {"center": c, "radius": outer}},
                                                  {"sphere": {"center": c, "radius": inner}}]}})
    d["name"] += "_shielded"
    return d


# ------------------------------------------------------------------------------------------------ sources near material
# a small mu_r 10 sphere (radius 0.02 m) on the axis below a point dipole just outside the domain sphere (radius 0.3 m):
# near a dipole |grad B| / |B| is about 3/r, so h |grad B| / |B| passes the threshold 1.5 before the refusal at two
# element diameters (a loop's wire, about 1/r, stays below 0.55)
NEAR_DIPOLE = {"type": "dipole", "center": [0.0, 0.0, 0.302], "moment_A_m2": [0.0, 0.0, 100.0]}


def near_design(gap: float, hs: float, axisymmetric: bool = True) -> dict:
    """The sphere `gap` below the dipole, element size `hs` on it (2D or 3D)."""
    zc = 0.302 - 0.02 - gap
    d = {"schema": "axionmultiphysics.design/1", "name": f"near_{'2d' if axisymmetric else '3d'}_{gap}",
         "materials": {"mu10": {"kind": "linear", "mu_r": 10.0}},
         "mesh": {"order": 2, "size": 0.04, "domain_radius": 0.3}, "background": copy.deepcopy(NEAR_DIPOLE)}
    if axisymmetric:
        d["regions"] = [{"name": "ball", "shape": {"disk": {"center": [0.0, zc], "radius": 0.02}}, "material": "mu10",
                         "mesh_size": hs}]
    else:
        d["symmetry"] = "3d"
        d["regions"] = [{"name": "ball", "solid": {"sphere": {"center": [0.0, 0.0, zc], "radius": 0.02}},
                         "material": "mu10", "mesh_size": hs}]
    return d


def dipole_sphere_design(gap: float, h: float, material: str, size: float = 0.03, gap_fill=None) -> dict:
    """A sphere of radius 0.05 m (mu_r 10 with mesh_size h, or a superconductor with surface_size h) on the axis below
    NEAR_DIPOLE (100 A m^2 at z = 0.302, 0.002 m outside the domain sphere), its top `gap` below the dipole (3D); the
    air's mesh.size `size`; `gap_fill` = (radius, mesh_size) adds a vacuum sphere centred in the gap between the
    sphere's top and the domain sphere, which refines the air there and changes nothing else."""
    zc = 0.302 - 0.05 - gap
    reg = {"name": "ball", "solid": {"sphere": {"center": [0.0, 0.0, zc], "radius": 0.05}}, "material": material}
    fill = f"_fill_{gap_fill[0]}_{gap_fill[1]}" if gap_fill else ""
    d = {"schema": "axionmultiphysics.design/1", "name": f"dipole_sphere_{material}_{h}_{gap}_{size}{fill}",
         "symmetry": "3d", "regions": [reg], "mesh": {"order": 2, "size": size, "domain_radius": 0.3},
         "background": copy.deepcopy(NEAR_DIPOLE)}
    if material == "mu10":
        d["materials"] = {"mu10": {"kind": "linear", "mu_r": 10.0}}
        reg["mesh_size"] = h
    else:
        d["mesh"]["surface_size"] = h
    if gap_fill:
        d["regions"].append({"name": "gap_fill", "material": "vacuum", "mesh_size": gap_fill[1],
                             "solid": {"sphere": {"center": [0.0, 0.0, 0.5 * (zc + 0.05 + 0.3)], "radius": gap_fill[0]}}})
    return d


def dipole_split_sphere_design(gap: float, h: float) -> dict:
    """dipole_sphere_design's mu_r 10 sphere split at its equator into two touching regions ('top', 'bottom'): a
    cluster, whose total force is the smooth layer's volume form around both."""
    d = dipole_sphere_design(gap, h, "mu10")
    sph = d["regions"][0]["solid"]
    zc = sph["sphere"]["center"][2]
    lower = {"box": {"min": [-0.1, -0.1, zc - 0.1], "max": [0.1, 0.1, zc]}}
    upper = {"box": {"min": [-0.1, -0.1, zc], "max": [0.1, 0.1, zc + 0.1]}}
    d["regions"] = [{"name": "top", "material": "mu10", "mesh_size": h,
                     "solid": {"difference": [copy.deepcopy(sph), lower]}},
                    {"name": "bottom", "material": "mu10", "mesh_size": h,
                     "solid": {"difference": [copy.deepcopy(sph), upper]}}]
    d["name"] = f"dipole_split_sphere_{h}_{gap}"
    return d


def dipole_sphere_force(gap: float, mu_r: float) -> float:
    """The force along z on dipole_sphere_design's sphere (N): the multipole series, F = -mu0 m dH_r/dr of the
    reaction field at the dipole."""
    m, a = NEAR_DIPOLE["moment_A_m2"][2], 0.05
    D = a + gap
    b = ref.applied_coefficients_dipole(m, D, 80)
    l = np.arange(len(b))
    f = (2 * l + 1) / (l * mu_r + l + 1)
    return float(MU0 * m * np.sum((l + 1) * (l + 2) * (f - 1) * b * a ** (2 * l + 1) * D ** (-(l + 3.0))))


def near_findings(res) -> list[dict]:
    """The background.source_near_material findings of a result."""
    return [f for f in res.data.get("findings", []) if f.get("code") == "background.source_near_material"]


# ------------------------------------------------------------------------------------------------ a wire in the force layer
# a superconducting sphere (radius 0.05 m, surface elements 2 mm; its force layer is 0.0173 m thick) and a loop coaxial
# with it (radius 0.05 m, 2e4 A) whose wire passes `gap` from the sphere's surface
WIRE_SPHERE_R, WIRE_LOOP_R, WIRE_AMPERE_TURNS = 0.05, 0.05, 2.0e4


def wire_loop_height(gap: float) -> float:
    """The distance from the sphere's centre to the loop's centre that puts the wire `gap` from the surface."""
    return math.sqrt((WIRE_SPHERE_R + gap) ** 2 - WIRE_LOOP_R ** 2)


def wire_layer_design(gap: float, axis=(0.0, 0.0, 1.0), axisymmetric: bool = True) -> dict:
    """The sphere at the origin and the loop's centre wire_loop_height(gap) along the unit vector `axis` (2D: z)."""
    n = np.asarray(axis, float) / np.linalg.norm(axis)
    zc = wire_loop_height(gap)
    d = {"schema": "axionmultiphysics.design/1", "name": f"wire_layer_{'2d' if axisymmetric else '3d'}_{gap}",
         "mesh": {"order": 2, "size": 0.02, "surface_size": 0.002, "domain_radius": 0.3},
         "background": {"type": "loop", "center": v(zc * n), "axis": v(n), "radius": WIRE_LOOP_R,
                        "ampere_turns": WIRE_AMPERE_TURNS}}
    if axisymmetric:
        d["regions"] = [{"name": "ball", "shape": {"disk": {"center": [0.0, 0.0], "radius": WIRE_SPHERE_R}},
                         "material": "superconductor"}]
        d["superconductors"] = [{"body": "ball"}]
    else:
        d["symmetry"] = "3d"
        d["regions"] = [{"name": "ball", "solid": {"sphere": {"center": [0.0, 0.0, 0.0], "radius": WIRE_SPHERE_R}},
                         "material": "superconductor"}]
    return d


def wire_layer_force(gap: float) -> float:
    """The force on the sphere along the loop's axis (N): the multipole series of the reference module."""
    return ref.force_on_sphere_coaxial_loop(WIRE_AMPERE_TURNS, WIRE_LOOP_R, wire_loop_height(gap), WIRE_SPHERE_R, 0.0)


# ------------------------------------------------------------------------------------------------ meshes (T13)
WRAPPER = """#!{python}
# Test-only wrapper of axmp-mesher: adds "domain_center" to the mesher's input, then runs the mesher.
import json, os, sys
path = sys.argv[1]
doc = json.load(open(path))
doc["domain_center"] = {center}
json.dump(doc, open(path, "w"), indent=1)
os.execv({mesher!r}, [{mesher!r}] + sys.argv[1:])
"""


def mesher_wrapper(directory: Path, real_mesher: str, center) -> Path:
    """An executable that meshes with the domain sphere centred at `center` (set AXMP_MESHER to it)."""
    path = Path(directory) / "axmp-mesher-centred"
    path.write_text(WRAPPER.format(python=sys.executable, center=v(center), mesher=str(real_mesher)))
    path.chmod(0o755)
    return path
