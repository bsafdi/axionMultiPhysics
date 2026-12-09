"""The designs of the tests of magnetic energies, co-energies, interaction potentials, forces at contacts and magnetic
loads in the mechanics (tests/test_forces_energy_axi.py, tests/test_forces_energy_3d.py,
tests/test_magnetic_loads_mechanics.py).

Writes cases.json next to this file: every design, its purpose and its parameters, fixed before any run. Generic
geometry (spheres, half spheres, a pot core with a flat armature, a ring core, a solenoid with a core, windings) and
the design format's laws: the knee law of the closed-form numbers (mu_r 1000, B_sat 2 T), a knee law with B_sat
1.5 T for the cores, the continuously differentiable table law of nonlinear_shell_solver.c1_table_law(), linear
mu_r = 10 and 30, and the ideal superconductor. Backgrounds: uniform, or the axisymmetric grid of a uniform field
plus a uniform gradient (B_z = B0 + G z, B_r = -G r / 2): its flux function is bilinear in (r^2, z), so the Hermite
grid reproduces it exactly, and moving a body by d along z in it is the same as changing B0 by G d on a fixed mesh.

    python tests/data/forces_energy/make_cases.py      # rewrites cases.json (test_cases_file_is_generated)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MU0 = 4e-7 * math.pi

KNEE = {"kind": "iron", "bh": "knee", "mu_r": 1000.0, "B_sat": 2.0}
KNEE15 = {"kind": "iron", "bh": "knee", "mu_r": 1000.0, "B_sat": 1.5}
C1_TABLE = {"kind": "iron", "bh": "table", "mu_r": 1000.0,
            "B": [0.3, 0.8, 1.2, 1.45, 1.6, 1.7, 2.2],
            "H": [60.0, 150.0, 400.0, 1500.0, 6000.0, 20000.0, 20000.0 + 0.5 / MU0]}
LIN10 = {"kind": "linear", "mu_r": 10.0}
LIN30 = {"kind": "linear", "mu_r": 30.0}
MECH_IRON = {"E_Pa": 200e9, "nu": 0.29, "alpha": 0.0, "notes": "illustrative values"}
MECH_HANGER = {"E_Pa": 28e9, "nu": 0.21, "alpha": 0.0, "notes": "illustrative glass-epoxy values"}
LAWS = {"knee": KNEE, "table": C1_TABLE, "linear10": LIN10, "superconductor": "nb"}

A = 0.1               # sphere radius (m)
G = 0.5               # background gradient (T/m): G A / B0 <= 0.17 over the cases
DOMAIN_2D = 0.5       # 2D domain radius (exterior map)
MESH_2D = {"coarse": 0.01, "fine": 0.005}
SPHERE_MESH_3D = {"coarse": {"size": 0.12, "surface_size": 0.05, "order": 2},
                  "fine": {"size": 0.12, "surface_size": 0.025, "order": 2}}
# order 2: at order 1 these meshes leave 4-12 % in the eggshell force and 8-17 % in the reaction energy (measured)


# ------------------------------------------------------------------------------------------------ helpers
def gradient_grid(B0, g, r_max=0.6, z_max=0.6, step=0.05):
    """The recipe of a grid of B_z = B0 + g z, B_r = -g r / 2 (harmonic; exact in the Hermite grid). The tests expand it
    with tests/_forces_energy_cases.expand_background (so that cases.json stays small)."""
    return {"recipe": "gradient", "B0": float(B0), "g": float(g), "r_max": r_max, "z_max": z_max, "step": step}


def expand_gradient(rec: dict) -> dict:
    """The design format's grid of a `gradient_grid` recipe."""
    B0, g, step = rec["B0"], rec["g"], rec["step"]
    n_r, n_z = round(rec["r_max"] / step) + 1, round(2 * rec["z_max"] / step) + 1
    rn = [round(i * step, 12) for i in range(n_r)]
    zn = [round(-rec["z_max"] + j * step, 12) for j in range(n_z)]
    Br, Bz = [], []
    for z in zn:
        for r in rn:
            Br.append(-0.5 * g * r)
            Bz.append(B0 + g * z)
    return {"type": "grid", "r": rn, "z": zn, "Br": Br, "Bz_grid": Bz, "scale": 1.0, "interpolation": "hermite",
            "source": "uniform field plus a uniform gradient: B_z = B0 + g z, B_r = -g r / 2",
            "notes": f"B0 = {B0!r} T, g = {g!r} T/m"}


def half_disk(z0, a, upper=True):
    """Meridian section of a half ball of radius a whose flat face lies at z = z0 (the upper or the lower half)."""
    if upper:
        return {"contour": {"start": [0.0, z0], "segments": [
            {"line": [a, z0]},
            {"ellipse": {"center": [0.0, z0], "axes": [a, a], "t": [0.0, math.pi / 2]}},
            {"line": [0.0, z0]}]}}
    return {"contour": {"start": [0.0, z0 - a], "segments": [
        {"ellipse": {"center": [0.0, z0], "axes": [a, a], "t": [-math.pi / 2, 0.0]}},
        {"line": [0.0, z0]},
        {"line": [0.0, z0 - a]}]}}


def full_disk(z0, a):
    return {"contour": {"start": [0.0, z0 - a], "segments": [
        {"ellipse": {"center": [0.0, z0], "axes": [a, a], "t": [-math.pi / 2, math.pi / 2]}},
        {"line": [0.0, z0 - a]}]}}


def mats(*pairs):
    out = {}
    for name, m in pairs:
        if isinstance(m, dict):
            out[name] = dict(m)
    return out


def mat_name(law):
    return "nb" if law == "superconductor" else law


def axi(name, materials, regions, h, background=None, domain=DOMAIN_2D, **extra):
    d = {"schema": "axionmultiphysics.design/1", "name": name,
         "description": "test of magnetic energies, interaction potentials and forces", "materials": materials,
         "regions": regions, "mesh": {"order": 2, "size": 0.05, "surface_size": h, "domain_radius": domain}}
    if background is not None:
        d["background"] = background
    d.update(extra)
    return d


def sph(c, r):
    return {"sphere": {"center": [float(x) for x in c], "radius": float(r)}}


def box(lo, hi):
    return {"box": {"min": [float(x) for x in lo], "max": [float(x) for x in hi]}}


def d3(name, materials, regions, mesh, background=None, **extra):
    d = {"schema": "axionmultiphysics.design/1", "name": name, "symmetry": "3d",
         "description": "test of magnetic energies, interaction potentials and forces in 3D", "materials": materials,
         "regions": regions, "mesh": dict(mesh)}
    if background is not None:
        d["background"] = background
    d.update(extra)
    return d


# ------------------------------------------------------------------------------------------------ cases
def cases() -> dict:
    out = {}

    def add(cid, purpose, d, **params):
        out[cid] = {"purpose": purpose, "params": params, "design": d}

    # ---- 2D: a sphere in a uniform field plus a gradient (Pi_c, virtual work by the shift of B0, Maxwell, closed forms)
    for law, B0s in (("knee", (0.3, 0.68, 1.0)), ("table", (0.3, 1.0)), ("linear10", (0.3, 1.0)),
                     ("superconductor", (0.3, 1.0))):
        for B0 in B0s:
            for mk, h in MESH_2D.items():
                m = mat_name(law)
                add(f"axi_ball_{law}_{B0:g}_{mk}", "sphere in a uniform field plus a gradient: Pi_c against the "
                    "closed form or the dual solver; force by Maxwell stress against -G dPi_c/dB0 and G m",
                    axi(f"ball_{law}", mats((m, LAWS[law])),
                        [{"name": "ball", "shape": full_disk(0.0, A), "material": m, "mesh_size": h, "surface_size": h}],
                        h, gradient_grid(B0, G)), law=law, B0=B0, G=G, a=A, mesh=mk, h=h)
    # ---- 2D: the same sphere in a uniform background (Pi_c(B0) closed form; its exterior part)
    for law, B0s in (("knee", (0.3, 0.668, 1.0, 3.0)), ("linear10", (1.0,)), ("superconductor", (1.0,))):
        for B0 in B0s:
            m = mat_name(law)
            add(f"axi_ball_uniform_{law}_{B0:g}", "Pi_c(B0) = -V int_0^B0 M db; the exterior part beyond the domain",
                axi(f"ball_uniform_{law}", mats((m, LAWS[law])),
                    [{"name": "ball", "shape": full_disk(0.0, A), "material": m, "mesh_size": 0.01,
                      "surface_size": 0.01}], 0.01, {"type": "uniform", "Bz": B0}), law=law, B0=B0, a=A)
    # ---- 2D: a winding in a background (the int J . A_bg term; the force on it in a gradient)
    for B0 in (0.5,):
        for kind, bg in (("uniform", {"type": "uniform", "Bz": B0}), ("gradient", gradient_grid(B0, G))):
            add(f"axi_winding_{kind}_{B0:g}", "winding in a background: Pi_c(B0) - Pi_c(0) = -m B0 (uniform); "
                "F_z = G m (gradient)",
                axi(f"winding_{kind}", {"cu": {"kind": "vacuum"}},
                    [{"name": "coil", "shape": {"rect": {"r": [0.10, 0.12], "z": [-0.01, 0.01]}}, "material": "cu",
                      "mesh_size": 0.004}], 0.004, bg,
                    windings=[{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 1.0e4}]),
                B0=B0, NI=1.0e4, r=[0.10, 0.12], z=[-0.01, 0.01], background=kind, G=G if kind == "gradient" else 0.0)
    # ---- 2D: a device with a circuit (persistent at a nonzero linkage, or driven) in a gradient background
    for ckind in ("persistent", "current"):
        for B0 in (0.79, 0.80, 0.81):
            circ = ({"name": "c", "type": "persistent", "flux_linkage": 1.5} if ckind == "persistent"
                    else {"name": "c", "type": "current", "current": -100.0})
            add(f"axi_device_{ckind}_{B0:g}", "iron sphere and a winding on a circuit, moved together in a gradient: "
                "the total force against -G dPi_c/dB0 (fixed linkage: Pi_c is the Lagrangian; fixed current)",
                axi(f"device_{ckind}", mats(("fe", KNEE), ("cu", {"kind": "vacuum"})),
                    [{"name": "ball", "shape": full_disk(0.0, 0.05), "material": "fe", "mesh_size": 0.004,
                      "surface_size": 0.004},
                     {"name": "ring", "shape": {"rect": {"r": [0.08, 0.09], "z": [-0.005, 0.005]}}, "material": "cu",
                      "mesh_size": 0.003}], 0.004, gradient_grid(B0, 2.0),
                    windings=[{"name": "w", "region": "ring", "type": "azimuthal", "turns": 100, "circuit": "c"}],
                    circuits=[circ]), circuit=ckind, B0=B0, G=2.0, step_B0=0.01)
    # ---- 2D: split sphere (contact across the field) and resolved gaps (the reference sweep)
    for B0 in (0.3, 1.0):
        for g in (0.0, 0.000125, 0.00025, 0.0005, 0.001, 0.002, 0.004):
            h = 0.005 if g == 0 else min(0.005, g)
            add(f"axi_split_{B0:g}_{g * 1000:g}mm", "two half balls cut across the field: the gap-opening force "
                "-pi a^2 mu0 M^2 / 4 at contact (virtual gap), and resolved gaps that converge to it",
                axi("split_ball", mats(("fe", KNEE)),
                    [{"name": "upper", "shape": half_disk(g / 2, A, True), "material": "fe", "mesh_size": 0.01,
                      "surface_size": h},
                     {"name": "lower", "shape": half_disk(-g / 2, A, False), "material": "fe", "mesh_size": 0.01,
                      "surface_size": h}], h, {"type": "uniform", "Bz": B0}), B0=B0, gap=g, a=A)
    # ---- 2D: sphere cut by the cone theta = 45 degrees (an axisymmetric contact with tangential H)
    b = math.pi / 4
    polar = {"contour": {"start": [0.0, 0.0], "segments": [
        {"line": [A * math.sin(b), A * math.cos(b)]},
        {"ellipse": {"center": [0.0, 0.0], "axes": [A, A], "t": [math.pi / 2 - b, math.pi / 2]}},
        {"line": [0.0, 0.0]}]}}
    rest = {"contour": {"start": [0.0, -A], "segments": [
        {"ellipse": {"center": [0.0, 0.0], "axes": [A, A], "t": [-math.pi / 2, math.pi / 2 - b]}},
        {"line": [0.0, 0.0]},
        {"line": [0.0, -A]}]}}
    for B0 in (0.3, 1.0):
        add(f"axi_cone_{B0:g}", "sphere cut by a cone at 45 degrees, in contact in a uniform field: the gap-opening "
            "force with tangential H on the contact (closed form by quadrature)",
            axi("cone_ball", mats(("fe", KNEE)),
                [{"name": "polar", "shape": polar, "material": "fe", "mesh_size": 0.005, "surface_size": 0.005},
                 {"name": "rest", "shape": rest, "material": "fe", "mesh_size": 0.005, "surface_size": 0.005}],
                0.005, {"type": "uniform", "Bz": B0}), B0=B0, beta=b, a=A)
    # ---- 2D: pot core with a flat armature (closed magnetic circuit): contact and the resolved-gap sweep
    cup = {"polygon": {"points": [[0.0, -0.06], [0.06, -0.06], [0.06, 0.0], [0.05, 0.0], [0.05, -0.05],
                                  [0.02, -0.05], [0.02, 0.0], [0.0, 0.0]]}}
    for law, mat, NI in (("linear30", LIN30, 1000.0), ("knee15", KNEE15, 2.0e4)):
        for g in (0.0, 0.0000625, 0.000125, 0.00025, 0.0005, 0.001, 0.002):
            regions = [{"name": "cup", "shape": cup, "material": "fe", "mesh_size": 0.003, "surface_size": 0.001},
                       {"name": "lid", "shape": {"rect": {"r": [0.0, 0.06], "z": [g, g + 0.01]}}, "material": "fe",
                        "mesh_size": 0.003, "surface_size": 0.001},
                       {"name": "coil", "shape": {"rect": {"r": [0.025, 0.045], "z": [-0.045, -0.005]}},
                        "material": "pack", "mesh_size": 0.003}]
            if g > 0:  # a named vacuum region fills the gap and sets its element size (g / 2), the rest unchanged
                regions.insert(0, {"name": "gapfill", "shape": {"rect": {"r": [0.0, 0.06], "z": [0.0, g]}},
                                   "material": "vac", "mesh_size": g / 2})
            add(f"axi_potcore_{law}_{g * 1e3:g}mm", "pot core and armature at contact (virtual gap) and at resolved "
                "gaps; the sweep extrapolated to contact",
                axi(f"potcore_{law}", mats(("fe", mat), ("pack", {"kind": "vacuum"}), ("vac", {"kind": "vacuum"})),
                    regions, 0.001, None, domain=0.3,
                    windings=[{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": NI}]),
                law=law, gap=g, NI=NI)
    # ---- 2D: ring core in the toroidal field of an enclosing poloidal winding (W' - W closed form)
    for NI in (500.0, 1200.0, 5.0e4):
        add(f"axi_toroid_{NI:g}", "ring core in a toroidal field H = NI / (2 pi r): coenergy_J - energy_J against the "
            "closed form over the core (vacuum and the winding contribute equally to both)",
            axi("toroid", mats(("fe", KNEE), ("pack", {"kind": "vacuum"})),
                [{"name": "wind", "shape": {"frame": {"r": [0.095, 0.155], "z": [-0.03, 0.03], "thickness": 0.002}},
                  "material": "pack", "mesh_size": 0.002},
                 {"name": "core", "shape": {"rect": {"r": [0.1, 0.15], "z": [-0.025, 0.025]}}, "material": "fe",
                  "mesh_size": 0.002}], 0.002, None, domain=0.4,
                windings=[{"name": "w", "region": "wind", "type": "poloidal", "ampere_turns": NI}]),
            NI=NI, r=[0.1, 0.15], height=0.05)
    # ---- 2D: solenoid with a saturating core on a driven circuit (W + W' = I Lambda; dW'/dI = Lambda; dW/dLambda = I)
    for I in (299.7, 300.0, 300.3):
        add(f"axi_solenoid_{I:g}", "solenoid and saturating core on a driven circuit: energy and co-energy identities",
            axi("solenoid", mats(("fe", KNEE15), ("pack", {"kind": "vacuum"})),
                [{"name": "core", "shape": {"rect": {"r": [0.0, 0.1], "z": [-0.2, 0.2]}}, "material": "fe",
                  "mesh_size": 0.01},
                 {"name": "coil", "shape": {"rect": {"r": [0.15, 0.17], "z": [-0.15, 0.15]}}, "material": "pack",
                  "mesh_size": 0.01}], 0.01, None, domain=0.6,
                windings=[{"name": "w", "region": "coil", "type": "azimuthal", "turns": 1000, "circuit": "c"}],
                circuits=[{"name": "c", "type": "current", "current": I}]), current=I, turns=1000)
    # ---- 2D: a superconductor next to saturating iron (the converged superconductor force; closure)
    for mk, h in MESH_2D.items():
        add(f"axi_sc_next_to_iron_{mk}", "superconducting sphere next to a saturating iron sphere in 1 T: forces close",
            axi("sc_iron", mats(("fe", KNEE)),
                [{"name": "ball", "shape": full_disk(0.0, 0.08), "material": "fe", "mesh_size": h, "surface_size": h},
                 {"name": "scball", "shape": full_disk(0.18, 0.06), "material": "nb", "mesh_size": h,
                  "surface_size": h}], h, {"type": "uniform", "Bz": 1.0}), mesh=mk)
    # ---- 2D mechanics: a free saturating sphere under its magnetic loads (Hill's mean-strain theorem): the vacuum
    # Maxwell traction on its surface and the interior magnetic stress tau = sym(H B^T) - pi I as a volume load
    fe_mech = dict(KNEE, mechanical=MECH_IRON)
    for B0 in (0.3, 1.0, 3.0):
        add(f"axi_mech_ball_{B0:g}", "free knee sphere in a uniform field with mechanics: mean strain against "
            "S : (mean stress of its vacuum Maxwell traction - tau), tau in the dipole form (the default)",
            axi("mech_ball", {"fe": fe_mech},
                [{"name": "ball", "shape": full_disk(0.0, A), "material": "fe", "mesh_size": 0.005,
                  "surface_size": 0.005}], 0.005, {"type": "uniform", "Bz": B0},
                mechanics={"supports": [], "cooldown": False}), B0=B0, a=A, E=MECH_IRON["E_Pa"], nu=MECH_IRON["nu"])
        add(f"axi_mech_split_{B0:g}", "the same sphere as two bonded half balls: the contact tractions cancel inside "
            "the bonded structure and tau loads both halves, so the mean strain is the whole sphere's",
            axi("mech_split", {"fe": fe_mech},
                [{"name": "upper", "shape": half_disk(0.0, A, True), "material": "fe", "mesh_size": 0.005,
                  "surface_size": 0.005},
                 {"name": "lower", "shape": half_disk(0.0, A, False), "material": "fe", "mesh_size": 0.005,
                  "surface_size": 0.005}], 0.005, {"type": "uniform", "Bz": B0},
                mechanics={"supports": [], "cooldown": False}), B0=B0, a=A, E=MECH_IRON["E_Pa"], nu=MECH_IRON["nu"])
    add("axi_mech_ball_minkowski_1", "the free knee sphere at 1 T with the selectable minkowski form of tau "
        "(pi = H . B - w)",
        axi("mech_ball", {"fe": fe_mech},
            [{"name": "ball", "shape": full_disk(0.0, A), "material": "fe", "mesh_size": 0.005,
              "surface_size": 0.005}], 0.005, {"type": "uniform", "Bz": 1.0},
            mechanics={"supports": [], "cooldown": False, "magnetic_stress_form": "minkowski"}),
        B0=1.0, a=A, E=MECH_IRON["E_Pa"], nu=MECH_IRON["nu"], form="minkowski")
    add("axi_mech_weak_ball", "a weakly magnetic sphere (mu_r 1.001) in 1 T: its strain is of order mu0 M^2 / (2 E), "
        "below 1e-4 B^2 / (2 mu0 E) (a surface traction alone would strain it by the free-space Maxwell stress)",
        axi("mech_weak", {"weak": {"kind": "linear", "mu_r": 1.001, "mechanical": MECH_IRON}},
            [{"name": "ball", "shape": full_disk(0.0, A), "material": "weak", "mesh_size": 0.005,
              "surface_size": 0.005}], 0.005, {"type": "uniform", "Bz": 1.0},
            mechanics={"supports": [], "cooldown": False}), B0=1.0, a=A, mu_r=1.001, E=MECH_IRON["E_Pa"],
        nu=MECH_IRON["nu"])
    add("axi_mech_magnetic_winding", "a structural region that is magnetic (linear, mu_r 10) and carries current: "
        "refused (div tau already contains mu0 J x H); an iron winding region is refused by the parser already",
        axi("mech_mag_winding", {"lin": dict(LIN10, mechanical=MECH_IRON)},
            [{"name": "coil", "shape": {"rect": {"r": [0.1, 0.12], "z": [-0.05, 0.05]}}, "material": "lin",
              "mesh_size": 0.005}], 0.005, None,
            windings=[{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 1.0e4}],
            mechanics={"supports": [{"region": "coil", "fix": "z"}], "cooldown": False}))
    # ---- 2D mechanics: armature held by a non-magnetic hanger on a pot core whose iron is not structural
    add("axi_mech_lid", "armature in contact with a pot core, hung from a supported non-magnetic hanger: the "
        "hanger's reaction balances the armature's magnetic force (vacuum faces plus contact faces)",
        axi("mech_lid", {"fe": dict(KNEE15), "fe_s": dict(KNEE15, mechanical=MECH_IRON),
                         "hanger": {"kind": "vacuum", "mechanical": MECH_HANGER}, "pack": {"kind": "vacuum"}},
            [{"name": "cup", "shape": cup, "material": "fe", "mesh_size": 0.003, "surface_size": 0.001},
             {"name": "lid", "shape": {"rect": {"r": [0.0, 0.06], "z": [0.0, 0.01]}}, "material": "fe_s",
              "mesh_size": 0.003, "surface_size": 0.001},
             {"name": "hanger", "shape": {"rect": {"r": [0.0, 0.01], "z": [0.01, 0.03]}}, "material": "hanger",
              "mesh_size": 0.003},
             {"name": "coil", "shape": {"rect": {"r": [0.025, 0.045], "z": [-0.045, -0.005]}}, "material": "pack",
              "mesh_size": 0.003}], 0.001, None, domain=0.3,
            windings=[{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 2.0e4}],
            mechanics={"supports": [{"region": "hanger", "fix": "all"}], "cooldown": False}))

    # ---- 3D: sphere in a uniform field plus a gradient (eggshell, surface form, virtual work, closed forms)
    for law, B0s in (("knee", (0.3, 1.0)), ("linear10", (1.0,)), ("superconductor", (1.0,))):
        for B0 in B0s:
            for mk, mesh in SPHERE_MESH_3D.items():
                m = mat_name(law)
                add(f"3d_ball_{law}_{B0:g}_{mk}", "3D sphere in a uniform field plus a gradient: Pi_c, eggshell and "
                    "surface forces against -G dPi_c/dB0 and the closed forms",
                    d3(f"ball3d_{law}", mats((m, LAWS[law])), [{"name": "ball", "solid": sph([0, 0, 0], A),
                                                                "material": m}], mesh, gradient_grid(B0, G, 0.7, 0.7)),
                    law=law, B0=B0, G=G, a=A, mesh=mk)
    # ---- 3D: split spheres, cut across (z = 0) and along (x = 0) the field, at contact and at two resolved gaps
    for cut, B0 in (("across", 1.0), ("along", 1.0), ("along", 3.0)):
        for g in (0.0,):
            if cut == "across":
                h1 = {"intersection": [sph([0, 0, g / 2], A), box([-A, -A, g / 2], [A, A, g / 2 + A])]}
                h2 = {"intersection": [sph([0, 0, -g / 2], A), box([-A, -A, -g / 2 - A], [A, A, -g / 2])]}
            else:
                h1 = {"intersection": [sph([g / 2, 0, 0], A), box([g / 2, -A, -A], [g / 2 + A, A, A])]}
                h2 = {"intersection": [sph([-g / 2, 0, 0], A), box([-g / 2 - A, -A, -A], [-g / 2, A, A])]}
            # Along the field the net force (12.5 kN) is a small part of the curved half's gross traction, whose surface
            # form at order 2 carries about 660 N at a surface size of 25 mm (measured: 5.3 % of the force, 1.6 % of
            # the across case's curved part) and 181 N at 12.5 mm (rate 1.9): that cut is meshed at 12.5 mm.
            mesh = {"size": 0.12, "surface_size": 0.025 if cut == "across" else 0.0125, "order": 2}
            add(f"3d_split_{cut}_{g * 1e3:g}mm" + ("" if B0 == 1.0 else f"_{B0:g}T"), "3D half balls cut " + cut +
                " the field: gap-opening force at contact against the closed form; resolved gaps for the sweep",
                d3("split3d", mats(("fe", KNEE)), [{"name": "h1", "solid": h1, "material": "fe"},
                                                   {"name": "h2", "solid": h2, "material": "fe"}], mesh,
                   {"type": "uniform", "Bz": B0}), cut=cut, gap=g, B0=B0, a=A)
    # ---- 3D: a tilted azimuthal winding in a uniform background (the int J . A_bg term; torque m x B)
    for theta in (30.0, 60.0):
        t = math.radians(theta)
        ax = [math.sin(t), 0.0, math.cos(t)]
        for B0 in (0.5, 1.0):
            add(f"3d_winding_{theta:g}deg_{B0:g}", "winding with its axis tilted from the background: "
                "Pi_c(1.0) - Pi_c(0.5) = -m (0.5 T) cos(theta); torque m x B",
                d3("winding3d", {"cu": {"kind": "vacuum"}},
                   [{"name": "coil", "solid": {"revolve": {"profile": {"rect": {"r": [0.10, 0.12], "z": [-0.01, 0.01]}},
                                                           "axis": ax}}, "material": "cu"}],
                   {"size": 0.12, "surface_size": 0.008, "order": 1}, {"type": "uniform", "Bz": B0},
                   windings=[{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 1.0e4,
                              "axis": {"origin": [0.0, 0.0, 0.0], "direction": ax}}]),
                theta_deg=theta, B0=B0, NI=1.0e4, r=[0.10, 0.12])
    # ---- 3D: device with a persistent circuit (linear sphere: 3D circuits do not take nonlinear iron yet)
    for B0 in (0.79, 0.80, 0.81):
        add(f"3d_device_persistent_{B0:g}", "3D linear sphere and a persistent winding at a nonzero linkage in a "
            "gradient: total force against -G dPi_c/dB0",
            d3("device3d", mats(("fe", LIN10), ("cu", {"kind": "vacuum"})),
               [{"name": "ball", "solid": sph([0, 0, 0], 0.05), "material": "fe"},
                {"name": "ring", "solid": {"revolve": {"profile": {"rect": {"r": [0.08, 0.09], "z": [-0.005, 0.005]}}}},
                 "material": "cu"}], {"size": 0.1, "surface_size": 0.01, "order": 2}, gradient_grid(B0, 2.0, 0.7, 0.7),
               windings=[{"name": "w", "region": "ring", "type": "azimuthal", "turns": 100, "circuit": "c"}],
               circuits=[{"name": "c", "type": "persistent", "flux_linkage": 1.5}]), B0=B0, G=2.0, step_B0=0.01)
    # ---- 3D: superconductor next to saturating iron, the converged superconductor force
    add("3d_sc_next_to_iron", "3D superconducting sphere next to a saturating iron sphere: forces against the 2D engine",
        d3("sc_iron3d", mats(("fe", KNEE)), [{"name": "ball", "solid": sph([0, 0, 0], 0.08), "material": "fe"},
                                             {"name": "scball", "solid": sph([0, 0, 0.18], 0.06), "material": "nb"}],
           {"size": 0.12, "surface_size": 0.03, "order": 2}, {"type": "uniform", "Bz": 1.0}))
    # ---- 3D mechanics: the free knee sphere (resultants) and the split sphere bonded
    add("3d_mech_ball", "3D free knee sphere with mechanics: the applied magnetic load is the vacuum Maxwell traction "
        "(net force and moment equal the magnetic ones)",
        d3("mech3d", {"fe": fe_mech}, [{"name": "ball", "solid": sph([0, 0, 0], A), "material": "fe"}],
           {"size": 0.12, "surface_size": 0.025, "order": 2}, gradient_grid(1.0, G, 0.7, 0.7),
           mechanics={"supports": [{"region": "ball", "fix": "all"}], "cooldown": False}), B0=1.0, G=G)
    return out


def main():
    (HERE / "cases.json").write_text(json.dumps(cases(), indent=1, sort_keys=True) + "\n", "utf-8")


if __name__ == "__main__":
    main()
