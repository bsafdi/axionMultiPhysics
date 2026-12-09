"""The designs of tests/test_background_nonlinear_3d.py (3D static solve with a background and nonlinear iron).

Writes cases.json next to this file: every design, its purpose and its parameters, fixed before any run. Generic
geometry (spheres, a spheroid, spherical shells, a solid cylinder in a solenoid) and the design format's two laws: the
knee law of the review's closed-form numbers (mu_r 1000, B_sat 2 T) and a continuously differentiable table law (its
last secant is 1/mu0, so dH/dB is continuous; the law of nonlinear_shell_solver.c1_table_law()). Backgrounds are
uniform, an axisymmetric grid of a uniform field plus a uniform gradient (B_z = B0 + g z, B_r = -g r / 2, whose flux
function is bilinear in (r^2, z) and is therefore reproduced exactly by the Hermite grid), or a grid of a coil's
vacuum field (built at test time from the recipe stored here, by tests/_coil_field.py).

    python tests/data/background_nonlinear_3d/make_cases.py      # rewrites cases.json (test_cases_file_is_generated)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MU0 = 4e-7 * math.pi

KNEE = {"kind": "iron", "bh": "knee", "mu_r": 1000.0, "B_sat": 2.0}
C1_TABLE = {"kind": "iron", "bh": "table", "mu_r": 1000.0,
            "B": [0.3, 0.8, 1.2, 1.45, 1.6, 1.7, 2.2],
            "H": [60.0, 150.0, 400.0, 1500.0, 6000.0, 20000.0, 20000.0 + 0.5 / MU0]}

# meshes (order 1; sizes in m): coarse and fine of each geometry (the fine one halves the surface size)
SPHERE_MESH = {"coarse": {"size": 0.12, "surface_size": 0.05, "order": 1},
               "fine": {"size": 0.12, "surface_size": 0.025, "order": 1}}
SHELL_MESH = {"coarse": {"size": 0.12, "surface_size": 0.03, "order": 1},
              "fine": {"size": 0.12, "surface_size": 0.015, "order": 1}}
CORE_MESH = {"size": 0.1, "surface_size": 0.02, "order": 1}
SC_MESH = {"size": 0.12, "surface_size": 0.03, "order": 1}
SPHEROID_MESH = {"size": 0.12, "surface_size": 0.03, "order": 1}


def sph(c, r):
    return {"sphere": {"center": [float(x) for x in c], "radius": float(r)}}


def rev(r, z):
    return {"revolve": {"profile": {"rect": {"r": [float(x) for x in r], "z": [float(x) for x in z]}}}}


def shell(c, a, b):
    return {"difference": [sph(c, b), sph(c, a)]}


def spheroid(a, c, axis):
    """Prolate spheroid, semi-axes a (equatorial) and c (polar), centred at the origin, polar axis along `axis`."""
    prof = {"contour": {"start": [0.0, -c], "segments": [
        {"ellipse": {"center": [0.0, 0.0], "axes": [a, c], "t": [-math.pi / 2, math.pi / 2]}}, {"line": [0.0, -c]}]}}
    return {"revolve": {"profile": prof, "axis": [float(x) for x in axis]}}


def gradient_grid(B0, g, r_max=0.7, z_max=0.7, step=0.05, interpolation="hermite", curl=None):
    """Grid of B_z = B0 + g z, B_r = -g r / 2 (harmonic). curl=L: B_z = B0 (1 + (r/L)^2), B_r = 0 instead (divergence
    free, curl B = -2 B0 r / L^2 along phi: not curl-free)."""
    n_r, n_z = int(round(r_max / step)) + 1, int(round(2 * z_max / step)) + 1
    rn = [round(i * step, 12) for i in range(n_r)]
    zn = [round(-z_max + j * step, 12) for j in range(n_z)]
    Br, Bz = [], []
    for z in zn:
        for r in rn:
            if curl is None:
                Br.append(-0.5 * g * r)
                Bz.append(B0 + g * z)
            else:
                Br.append(0.0)
                Bz.append(B0 * (1 + (r / curl) ** 2))
    src = ("uniform field plus a uniform gradient: B_z = B0 + g z, B_r = -g r / 2" if curl is None else
           "divergence-free, not curl-free: B_z = B0 (1 + (r/L)^2), B_r = 0")
    return {"type": "grid", "r": rn, "z": zn, "Br": Br, "Bz_grid": Bz, "scale": 1.0, "interpolation": interpolation,
            "source": src, "notes": f"B0 = {B0} T, g = {g} T/m, L = {curl} m"}


def design(name, materials, regions, mesh, background=None, **extra):
    d = {"schema": "axionmultiphysics.design/1", "name": name, "symmetry": "3d",
         "description": "test of the 3D static solve with a background field and nonlinear iron", "materials": materials,
         "regions": regions, "mesh": dict(mesh)}
    if background is not None:
        d["background"] = background
    d.update(extra)
    return d


def cases() -> dict:
    out = {}

    def add(cid, purpose, d, **params):
        out[cid] = {"purpose": purpose, "params": params, "design": d}

    # ---- saturating sphere in a uniform background (closed form: nonlinear_magnetic_reference.ellipsoid_axial, N = 1/3)
    R = 0.1
    for law, mat, B0s in (("knee", KNEE, (0.3, 0.668, 1.0, 3.0)), ("table", C1_TABLE, (0.15, 0.5, 1.0, 3.0))):
        for B0 in B0s:
            for mk, m in SPHERE_MESH.items():
                add(f"sphere_{law}_{B0:g}_{mk}", "saturating sphere against the ellipsoid closed form; mesh pair",
                    design(f"sphere_{law}", {"fe": mat}, [{"name": "ball", "solid": sph([0, 0, 0], R), "material": "fe"}],
                           m, {"type": "uniform", "Bz": B0}), law=law, B0=B0, R=R, mesh=mk)
    # ---- tilted prolate spheroid (c/a = 2, polar axis 30 degrees from z) in a uniform 1 T background
    th = math.radians(30.0)
    add("spheroid_knee_tilted", "spheroid in an oblique field against the two-equation closed form",
        design("spheroid", {"fe": KNEE}, [{"name": "body", "solid": spheroid(0.06, 0.12, [math.sin(th), 0, math.cos(th)]),
                                           "material": "fe"}], SPHEROID_MESH, {"type": "uniform", "Bz": 1.0}),
        a=0.06, c=0.12, angle_deg=30.0, B0=1.0)
    # ---- spherical shell a = 0.12, b = 0.15 in a gradient background (reference: nonlinear_shell_solver)
    for law, mat in (("knee", KNEE), ("table", C1_TABLE)):
        for mk, m in SHELL_MESH.items():
            add(f"shell_{law}_gradient_{mk}", "saturating shell in a gradient background against the independent "
                "scalar-potential solver; mesh pair", design(f"shell_{law}", {"fe": mat},
                [{"name": "shell", "solid": shell([0, 0, 0], 0.12, 0.15), "material": "fe"}], m, gradient_grid(0.3, 0.6)),
                law=law, a=0.12, b=0.15, B0=0.3, g=0.6, mesh=mk)
    # ---- the same shells in a uniform background (the reaction potential's -A_bg is linear, which order-1 elements
    #      represent exactly, so the cavity field carries no interpolation error of the background), and the gradient
    #      background at order 2 (whose elements represent the quadratic -A_bg exactly)
    for law, mat in (("knee", KNEE), ("table", C1_TABLE)):
        for mk, m in SHELL_MESH.items():
            add(f"shell_{law}_uniform_{mk}", "saturating shell in a uniform background against the independent "
                "scalar-potential solver; mesh pair", design(f"shell_{law}", {"fe": mat},
                [{"name": "shell", "solid": shell([0, 0, 0], 0.12, 0.15), "material": "fe"}], m,
                {"type": "uniform", "Bz": 0.3}), law=law, a=0.12, b=0.15, B0=0.3, g=0.0, mesh=mk)
        add(f"shell_{law}_gradient_order2", "saturating shell in a gradient background at order 2",
            design(f"shell_{law}", {"fe": mat}, [{"name": "shell", "solid": shell([0, 0, 0], 0.12, 0.15),
                   "material": "fe"}], dict(SHELL_MESH["coarse"], order=2), gradient_grid(0.3, 0.6)),
            law=law, a=0.12, b=0.15, B0=0.3, g=0.6, mesh="order2")
    # ---- the same iron driven by a winding and by that winding's field as a grid background (identical meshes)
    core = {"name": "core", "solid": rev([0.0, 0.06], [-0.1, 0.1]), "material": "fe"}
    pring = {"name": "pickup_ring", "solid": rev([0.08, 0.09], [-0.01, 0.01]), "material": "nb"}
    cu = {"name": "cu_ring", "solid": rev([0.06, 0.07], [0.05, 0.07]), "material": "copper"}
    coil = {"r": [0.16, 0.18], "z": [-0.2, 0.2], "NI": 6.27e5}
    pick = {"type": "azimuthal", "conductor": "pickup_ring"}
    for law, mat in (("knee", KNEE), ("linear", {"kind": "linear", "mu_r": 1000.0})):
        add(f"core_{law}_winding", "core driven by a winding (the trusted total-field path)",
            design(f"core_{law}", {"fe": mat}, [core, {"name": "coil", "solid": rev(coil["r"], coil["z"]),
                                                     "material": "winding"}, pring, cu], CORE_MESH,
                   windings=[{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": coil["NI"]}],
                   pickup=pick), law=law)
        # the coil stays a winding region (with no current) so that the mesher sees the same geometry: a vacuum
        # region would be meshed as the surrounding air (measured: half the elements)
        add(f"core_{law}_background", "the same core driven by the winding's vacuum field as a grid background",
            design(f"core_{law}", {"fe": mat}, [core, {"name": "coil", "solid": rev(coil["r"], coil["z"]),
                                                   "material": "winding"}, pring, cu], CORE_MESH, None,
                   windings=[{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 0.0}], pickup=pick),
            law=law, coil=coil, grid={"r": [0.0, 0.8, 0.01], "z": [-0.8, 0.8, 0.01]})
    # ---- linear limit, uniform background: knee law far below its knee against the linear material (with a
    #      winding, a superconducting pickup ring and a copper ring on the iron: fields, forces, Psi, L_p, Gamma)
    for law, mat in (("knee", {"kind": "iron", "bh": "knee", "mu_r": 100.0, "B_sat": 1000.0}),
                     ("linear", {"kind": "linear", "mu_r": 100.0})):
        add(f"limit_uniform_{law}", "linear limit with a uniform background",
            design(f"limit_{law}", {"fe": mat}, [core, {"name": "coil", "solid": rev(coil["r"], coil["z"]),
                   "material": "winding"}, pring, cu], CORE_MESH, {"type": "uniform", "Bz": 0.2},
                   windings=[{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 2e4}], pickup=pick),
            law=law)
    # ---- linear limit, grid background (a coil's field: not polynomial, so the two quadrature rules differ)
    loop = {"r": [0.30, 0.31], "z": [0.25, 0.26], "NI": 1.0e5}
    for law, mat in (("knee", {"kind": "iron", "bh": "knee", "mu_r": 10.0, "B_sat": 1000.0}),
                     ("linear", {"kind": "linear", "mu_r": 10.0})):
        for mk, m in SPHERE_MESH.items():
            add(f"limit_grid_{law}_{mk}", "linear limit with a grid background; quadrature rate under refinement",
                design(f"limit_grid_{law}", {"fe": mat}, [{"name": "ball", "solid": sph([0, 0, 0], R), "material": "fe"}],
                       m, None), law=law, coil=loop, grid={"r": [0.0, 0.6, 0.02], "z": [-0.6, 0.6, 0.02]}, mesh=mk)
    # ---- a superconducting sphere next to a saturating iron sphere in a uniform background
    add("sc_next_to_iron", "zero total field in a superconductor next to saturating iron; force closure",
        design("sc_iron", {"fe": KNEE}, [{"name": "ball", "solid": sph([0, 0, 0], 0.08), "material": "fe"},
                                          {"name": "scball", "solid": sph([0, 0, 0.18], 0.06), "material": "nb"}],
               SC_MESH, {"type": "uniform", "Bz": 1.0}))
    add("sc_next_to_linear", "the same with a linear sphere (mu_r 1000): the closure measured on the linear path",
        design("sc_lin", {"fe": {"kind": "linear", "mu_r": 1000.0}}, [
            {"name": "ball", "solid": sph([0, 0, 0], 0.08), "material": "fe"},
            {"name": "scball", "solid": sph([0, 0, 0.18], 0.06), "material": "nb"}], SC_MESH, {"type": "uniform", "Bz": 1.0}))
    # ---- background checks of section 4.1: grid edge, bilinear grid, not curl-free, cancellation
    ball = lambda mat: {"name": "ball", "solid": sph([0, 0, 0], R), "material": mat}
    # a named vacuum region filling a shell's hole: the reference field of the indicators is taken over named vacuum
    # regions enclosed by magnetic material (measured: a vacuum region is its own region in 3D, the mesh nearly as
    # without it)
    cavity = {"name": "cavity", "solid": sph([0, 0, 0], 0.12), "material": "vac"}
    lin100 = {"kind": "linear", "mu_r": 100.0}
    cut = gradient_grid(0.5, 0.0, r_max=0.05, z_max=0.4, step=0.01)        # r <= 0.05 cuts the sphere (R = 0.1)
    for law, mat in (("knee", KNEE), ("linear", lin100)):
        add(f"edge_{law}", "a magnetic region crossing the grid's edge r = 0.05 (uniform 0.5 T inside the grid)",
            design(f"edge_{law}", {"fe": mat}, [ball("fe")], SPHERE_MESH["coarse"], cut), law=law, sheet_A_per_m=0.5 / MU0)
        add(f"bilinear_{law}", "a bilinear grid background over the whole domain",
            design(f"bilinear_{law}", {"fe": mat}, [ball("fe")], SPHERE_MESH["coarse"],
                   gradient_grid(0.3, 0.6, interpolation="bilinear")), law=law)
        add(f"inside_{law}", "the same sphere well inside a Hermite grid (no finding)",
            design(f"inside_{law}", {"fe": mat}, [ball("fe")], SPHERE_MESH["coarse"], gradient_grid(0.3, 0.6)), law=law)
        add(f"notcurlfree_{law}", "a shell, with a named vacuum cavity, in a divergence-free background that is not "
            "curl-free", design(f"notcurlfree_{law}", {"fe": mat, "vac": {"kind": "vacuum"}}, [
                {"name": "shell", "solid": shell([0, 0, 0], 0.12, 0.15), "material": "fe"}, cavity],
                SHELL_MESH["coarse"], gradient_grid(0.3, 0.0, curl=0.3)), law=law)
    for kind, bg in (("gradient", gradient_grid(0.05, 0.1)), ("uniform", {"type": "uniform", "Bz": 0.05})):
        add(f"cancellation_{kind}", "an unsaturated high-permeability shell: the shielded cavity field against the "
            "background's interpolation error", design(f"cancellation_{kind}", {"fe": KNEE, "vac": {"kind": "vacuum"}}, [
                {"name": "shell", "solid": shell([0, 0, 0], 0.12, 0.15), "material": "fe"}, cavity],
                SHELL_MESH["coarse"], bg), kind=kind)
    # ---- the gauge warning: the shells of benchmarks/gauge_bias_3d.py (mu_r 5e4) and a low-permeability one
    for mu in (5e4, 100.0):
        add(f"gauge_shell_mu{mu:g}", "warning static.gauge_bias above the measured permeability threshold",
            design(f"gauge_shell_{mu:g}", {"fe": {"kind": "iron", "bh": "knee", "mu_r": mu, "B_sat": 1.5}}, [
                {"name": "shell", "solid": shell([0, 0, 0], 0.12, 0.15), "material": "fe"}], SHELL_MESH["coarse"],
                {"type": "uniform", "Bz": 0.05}), mu_r=mu)
    # ---- iron without a background (history, legacy line search): the existing saturated-core 3D design, order 1
    add("iron_no_background", "3D Newton without a background: the history key and the unchanged line search",
        design("iron_nobg", {}, [{"name": "coil", "solid": rev([0.5, 0.6], [-0.2, 0.2]), "material": "winding"},
                                 {"name": "core", "solid": rev([0.0, 0.4], [-0.3, 0.3]), "material": "iron"}],
               {"size": 0.3, "surface_size": 0.15, "order": 1},
               windings=[{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 3e6}]))
    return out


def main():
    data = {"format": "axionmultiphysics.test_cases/1", "generator": "tests/data/background_nonlinear_3d/make_cases.py",
            "cases": cases()}
    text = json.dumps(data, indent=1, sort_keys=False) + "\n"
    (HERE / "cases.json").write_text(text)
    return text


if __name__ == "__main__":
    main()
    print(len(json.loads((HERE / "cases.json").read_text())["cases"]), "cases written to", HERE / "cases.json")
