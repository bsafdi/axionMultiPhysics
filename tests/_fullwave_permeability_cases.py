"""Designs, materials and result readers for the tests of the full-wave (RF) permeability of magnetic material at a
static bias (tests/test_fullwave_permeability_axi.py, tests/test_fullwave_permeability_3d.py,
tests/test_fullwave_permeability_grammar.py). Closed forms: tests/reference/fullwave_permeability_reference.py.

Every geometry is generic (a coaxial line, a ring core, a ring in a sleeve, a sphere in a loop, a cylinder in a coil)
and every law is a literature closed form sampled into a table, a legacy form of the design format, or a linear
material. Reversible data are synthetic: constant, linear in B, or a Debye relaxation in f.

Geometries (lengths in m):

* ``ring_core``: a toroidal core (r 0.08-0.12, z +-0.05) inside a toroidal bias winding (a frame carrying poloidal
  current: the static field in the core is toroidal, H = NI / (2 pi r)), in a copper coax read out through a port at
  its open bottom (a TM readout: the RF field is toroidal, parallel to the bias). A copper block sits on the core's top
  face. With ``B0`` a uniform axial background and no winding: a poloidal bias, transverse to the readout.
* ``filled_coax``: the sealed coax of tests/test_fullwave.py with copper walls (transparent to the static field, perfect
  conductors at RF), both stubs filled with the material, the port gap vacuum; a uniform axial background (and the
  small coil of that test) give a poloidal bias, transverse to the TEM field.
* ``sleeve``: a superconducting ring (R 0.1, wire radius 0.004) in a coaxial sleeve (outer radius 0.012) that touches
  it, inside a toroidal bias winding: the ring's RF field circles the wire in the r-z plane, transverse to the bias.
* ``sphere_loop``: the sphere (radius 0.05, exact arcs) at the centre of a superconducting loop (radius 0.5) of
  tests/test_fullwave.py; its static field from a small coil or a uniform axial background.
* ``core_mixed``: an iron cylinder on the axis (r 0.06, z +-0.1) in a uniform axial background with a pickup ring
  around its middle: a bias of every orientation in the r-z plane against the readout field.
* ``biased_core``: the geometry of the 3D full-wave design of the before/after harness (a core in the field of a
  coil, a slit superconducting pickup ring) with the core annular (r 0.04-0.1) and a copper disk
  inside it (iron on the field side of every face of it), in both engines (``three_d``); the bias from the coil
  (mostly along the readout field in the core) or from a winding frame around the core (toroidal: across it).
* ``fw2d_coax``: the imported-mesh coaxial line of benchmarks/fw2d_validation.py (the 2D imported-mesh engine,
  ``rf_only``: no static field), filled with the material and shorted at its end.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "reference"))
import fullwave_permeability_reference as ref  # noqa: E402

SCHEMA = "axionmultiphysics.design/1"
MU0 = ref.MU0

# ------------------------------------------------------------------------------------------------------- laws
# Froehlich-Kennelly M(H) = Ms H / (a + H), Js = mu0 Ms = 2.0 T, initial relative permeability 1e4 (Froehlich 1881;
# Kennelly 1891), sampled at these H: the object table of the small-signal tests (tests/_small_signal_cases.py), so
# that the initial permeability that a consumer of the unbiased mu_r would use (1e4) is far from every reversible
# value below.
FK_JS_T, FK_MU_R = 2.0, 1.0e4
FK_H = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0, 700.0, 1000.0, 2000.0, 5000.0,
        1.0e4, 2.0e4, 5.0e4, 1.0e5, 2.0e5]


def _fk_B(H: float) -> float:
    Ms = FK_JS_T / MU0
    a = Ms / (FK_MU_R - 1.0)
    return float(f"{MU0 * (H + Ms * H / (a + H)):.12g}")


FK_B = [_fk_B(h) for h in FK_H]
FK_SOURCE = ("Froehlich-Kennelly law M = Ms H/(a + H), Js = 2.0 T, initial relative permeability 1e4 "
             "(Froehlich 1881; Kennelly 1891), sampled")

KNEE = {"kind": "iron", "bh": "knee", "mu_r": 1000.0, "B_sat": 2.0}
VACUUM = {"kind": "linear", "mu_r": 1.0}

# Rows of the reversible data. Every frequency a test sweeps is one of these rows, and the data are constant or linear
# in B over the columns from B_FIRST on, so that every interpolation that reproduces linear functions gives the
# tabulated values there, whatever the interpolation of the reversible data.
F_ROWS = [1.0e2, 3.0e2, 1.0e3, 3.0e3, 1.0e4, 3.0e4, 1.0e5, 3.0e5, 1.0e6, 3.0e6, 1.0e7]
# At B = 0 an isotropic material has no direction, so the parser requires the two tables to agree there (to 1e-6 at
# every frequency). The column B = 0 holds their common value ZERO_BIAS (the orientation average (mu_p + 2 mu_t)/3,
# equal to the data of isotropic data), and the data of the test hold from B_FIRST = 0.1 mT on: every static bias of
# these tests is far above it, so the tensor at the bias is the data's.
B_FIRST = 1.0e-4
B_COLS = [0.0, B_FIRST, 1.0, 2.0, 4.0]


def linear(mu_r: float, **extra) -> dict:
    return {"kind": "linear", "mu_r": float(mu_r), **extra}


def _fn(value):
    return value if callable(value) else (lambda f, B: value)


def zero_bias(parallel, transverse):
    """The common value of the two tables at B = 0: (mu_p + 2 mu_t)/3 of the data at B = 0 (isotropic data: theirs)."""
    p, t = _fn(parallel), _fn(transverse)
    return lambda f: (complex(p(f, 0.0)) + 2 * complex(t(f, 0.0))) / 3


def data_table(value, f_rows=None, at_zero=None) -> dict:
    """A reversible table from value(f, B) -> complex (or a constant); at_zero(f): its value at B = 0 (default: the
    data's)."""
    f_rows = F_ROWS if f_rows is None else f_rows
    fn = _fn(value)
    z = at_zero if at_zero is not None else (lambda f: fn(f, 0.0))
    return ref.table(f_rows, B_COLS, [[complex(z(f)) if B == 0.0 else complex(fn(f, B)) for B in B_COLS]
                                      for f in f_rows])


def reversible(parallel, transverse, f_rows=None) -> dict:
    """bh.small_signal with reversible data: parallel / transverse are constants or functions of (f, B), the two
    tables agreeing at B = 0 (zero_bias)."""
    z = zero_bias(parallel, transverse)
    return {"model": "reversible", "mu_r_parallel": data_table(parallel, f_rows, z),
            "mu_r_transverse": data_table(transverse, f_rows, z)}


def object_law(small_signal: dict | None = None, curve: str = "normal", **extra) -> dict:
    """An iron material with the object table law; ``small_signal`` is put inside the bh object (None: left out)."""
    bh = {"law": "table", "H_A_m": list(FK_H), "B_T": list(FK_B), "curve": curve, "source": FK_SOURCE}
    if small_signal is not None:
        bh["small_signal"] = copy.deepcopy(small_signal)
    return {"kind": "iron", "bh": bh, **extra}


def obj(parallel, transverse, f_rows=None, **extra) -> dict:
    """Object law with reversible data (the usual material of these tests)."""
    return object_law(reversible(parallel, transverse, f_rows), **extra)


# -------------------------------------------------------------------------------------------------- geometry
def _mesh2d(surface=0.005, size=0.05, radius=0.6, order=2):
    return {"order": order, "size": size, "surface_size": surface, "domain_radius": radius}


RING_CORE = {"r": [0.08, 0.12], "z": [-0.05, 0.05]}
RING_FREQS = [3.0e4, 1.0e5, 3.0e5]


def ring_core(material: dict, NI: float = 0.0, *, B0: float = 0.0, freqs=RING_FREQS, block: bool = True) -> dict:
    """Toroidal core in a copper coax read out by a port (TM): toroidal bias winding of NI ampere-turns, or (NI = 0) a
    uniform axial background B0."""
    regions = [
        {"name": "coax", "shape": {"union": [{"rect": {"r": [0.05, 0.06], "z": [-0.15, 0.16]}},
                                             {"rect": {"r": [0.2, 0.21], "z": [-0.15, 0.16]}},
                                             {"rect": {"r": [0.06, 0.2], "z": [0.15, 0.16]}}]},
         "material": "copper", "mesh_size": 0.005},
        {"name": "port", "shape": {"rect": {"r": [0.06, 0.2], "z": [-0.15, -0.14]}}, "material": "vacuum"},
        {"name": "core", "shape": {"rect": copy.deepcopy(RING_CORE)}, "material": "fe", "mesh_size": 0.004,
         "surface_size": 0.004},
    ]
    if NI:
        regions.insert(2, {"name": "bias_winding",
                           "shape": {"frame": {"r": [0.07, 0.13], "z": [-0.07, 0.07], "thickness": 0.005}},
                           "material": "winding", "mesh_size": 0.005})
    if block:
        regions.append({"name": "block", "shape": {"rect": {"r": [0.095, 0.105], "z": [0.05, 0.056]}},
                        "material": "copper", "mesh_size": 0.002, "surface_size": 0.002})
    d = {"schema": SCHEMA, "name": "fw_ring_core",
         "description": "a toroidal core in a coaxial line read out by a port, biased along or across the readout",
         "materials": {"fe": copy.deepcopy(material)}, "regions": regions,
         "pickup": {"type": "poloidal", "port": "port", "inside_point": [0.17, 0.0]},
         "fullwave": {"frequencies": [float(f) for f in freqs]},
         "mesh": _mesh2d()}
    if NI:
        d["windings"] = [{"name": "bias", "region": "bias_winding", "type": "poloidal", "ampere_turns": float(NI)}]
    if B0:
        d["background"] = {"type": "uniform", "Bz": float(B0)}
    return d


def ring_core_NI(H_mid: float) -> float:
    """Ampere-turns for the bias H_mid at the core's mid radius 0.1 m."""
    return 2 * math.pi * 0.1 * H_mid


COAX = {"a": 0.05, "b": 0.15, "t": 0.02, "g": 0.005, "l1": 0.6, "l2": 0.3}


def filled_coax(material: dict | None, freqs, *, B0: float = 0.3) -> dict:
    """The sealed two-stub coax of tests/test_fullwave.py with copper walls, both stubs filled with ``material``
    (None: vacuum), in a uniform axial background B0 (a poloidal bias, transverse to the TEM field)."""
    a1, b1, t, g, l1, l2 = (COAX[k] for k in ("a", "b", "t", "g", "l1", "l2"))
    body = {"union": [{"rect": {"r": [0.0, a1], "z": [-l2 - t, g + l1 + t]}},
                      {"rect": {"r": [b1, b1 + t], "z": [-l2 - t, g + l1 + t]}},
                      {"rect": {"r": [a1, b1], "z": [g + l1, g + l1 + t]}},
                      {"rect": {"r": [a1, b1], "z": [-l2 - t, -l2]}}]}
    regions = [{"name": "coax", "shape": body, "material": "copper"}]
    if material is not None:
        regions += [{"name": "fill1", "shape": {"rect": {"r": [a1, b1], "z": [g, g + l1]}}, "material": "fe"},
                    {"name": "fill2", "shape": {"rect": {"r": [a1, b1], "z": [-l2, 0.0]}}, "material": "fe"}]
    regions += [{"name": "port", "shape": {"rect": {"r": [a1, b1], "z": [0.0, g]}}, "material": "vacuum"},
                {"name": "coil", "shape": {"rect": {"r": [0.3, 0.32], "z": [-0.1, 0.1]}}, "material": "winding"}]
    d = {"schema": SCHEMA, "name": "fw_filled_coax",
         "description": "a sealed coaxial line with filled stubs, read out between them",
         "regions": regions,
         "windings": [{"region": "coil", "type": "azimuthal", "ampere_turns": 1e3}],
         "pickup": {"type": "poloidal", "port": "port", "inside_point": [0.1, 0.3]},
         "fullwave": {"frequencies": [float(f) for f in freqs]},
         "mesh": {"order": 2, "size": 0.03, "surface_size": 0.0075}}
    if material is not None:
        d["materials"] = {"fe": copy.deepcopy(material)}
    if B0:
        d["background"] = {"type": "uniform", "Bz": float(B0)}
    return d


SLEEVE = {"R": 0.1, "rho_w": 0.004, "rho_i": 0.012}
SLEEVE_FREQS = [3.0e4, 1.0e5, 3.0e5]


def sleeve(material: dict, NI: float, freqs=SLEEVE_FREQS) -> dict:
    """A superconducting ring in a coaxial sleeve inside a toroidal bias winding (the transverse sleeve of the
    small-signal tests), read out by the ring (TE)."""
    R, rw, ri = SLEEVE["R"], SLEEVE["rho_w"], SLEEVE["rho_i"]
    gap, t = 0.4 * (ri - rw), 0.002
    frame = {"frame": {"r": [R - ri - gap - t, R + ri + gap + t], "z": [-ri - gap - t, ri + gap + t], "thickness": t}}
    return {"schema": SCHEMA, "name": "fw_sleeve",
            "description": "a superconducting ring in a coaxial magnetic sleeve inside a toroidal winding",
            "materials": {"fe": copy.deepcopy(material)},
            "regions": [{"name": "bias_winding", "shape": frame, "material": "winding", "mesh_size": t,
                         "surface_size": t},
                        {"name": "sleeve", "shape": {"disk": {"center": [R, 0.0], "radius": ri}}, "material": "fe",
                         "mesh_size": 0.0015, "surface_size": 0.0015},
                        {"name": "wire", "shape": {"disk": {"center": [R, 0.0], "radius": rw}}, "material": "nb",
                         "mesh_size": 0.0008, "surface_size": 0.0008}],
            "windings": [{"name": "bias", "region": "bias_winding", "type": "poloidal", "ampere_turns": float(NI)}],
            "superconductors": [{"body": "wire", "azimuthal_slit": True}],
            "pickup": {"type": "azimuthal", "conductor": "wire"},
            "fullwave": {"frequencies": [float(f) for f in freqs]},
            "mesh": _mesh2d(surface=0.002, size=0.03, radius=0.4)}


def sleeve_NI(H_mid: float) -> float:
    return 2 * math.pi * SLEEVE["R"] * H_mid


SPHERE = {"a": 0.05, "R_loop": 0.5, "b": 0.005}


def sphere_loop(material: dict | None, freqs, *, B0: float = 0.0, coil: bool = True, h: float = 0.0015) -> dict:
    """A sphere (exact arcs) at the centre of a superconducting loop (tests/test_fullwave.py): the loop is the pickup
    (TE); the static field from a small coil and/or a uniform axial background B0. ``material`` None: vacuum."""
    a, R, b = SPHERE["a"], SPHERE["R_loop"], SPHERE["b"]
    ball = {"name": "ball", "shape": {"contour": {"start": [0.0, -a], "segments": [
        {"ellipse": {"center": [0.0, 0.0], "axes": [a, a], "t": [-math.pi / 2, math.pi / 2]}},
        {"line": [0.0, -a]}]}}, "material": "fe" if material is not None else "vacuum", "mesh_size": h}
    regions = [{"name": "ring", "shape": {"disk": {"center": [R, 0.0], "radius": b}}, "material": "nb"}, ball]
    d = {"schema": SCHEMA, "name": "fw_sphere_loop",
         "description": "a sphere at the centre of a superconducting loop",
         "regions": regions,
         "superconductors": [{"body": "ring", "azimuthal_slit": True}],
         "pickup": {"type": "azimuthal", "conductor": "ring"},
         "fullwave": {"frequencies": [float(f) for f in freqs]},
         "mesh": {"order": 2, "size": 0.05, "surface_size": 0.002, "domain_radius": 1.0}}
    if material is not None:
        d["materials"] = {"fe": copy.deepcopy(material)}
    if coil:
        regions.append({"name": "coil", "shape": {"rect": {"r": [0.2, 0.21], "z": [-0.3, -0.29]}},
                        "material": "winding"})
        d["windings"] = [{"region": "coil", "type": "azimuthal", "ampere_turns": 1.0}]
    if B0:
        d["background"] = {"type": "uniform", "Bz": float(B0)}
    return d


def core_mixed(material: dict, B0: float, freqs) -> dict:
    """An iron cylinder on the axis in a uniform axial background, a slit pickup ring around its middle and a copper
    ring on its outer face (iron on the field side of the copper's inner face)."""
    return {"schema": SCHEMA, "name": "fw_core_mixed",
            "description": "an iron cylinder in a uniform axial background with a pickup ring around it",
            "materials": {"fe": copy.deepcopy(material)},
            "regions": [{"name": "core", "shape": {"rect": {"r": [0.0, 0.06], "z": [-0.1, 0.1]}}, "material": "fe",
                         "mesh_size": 0.005, "surface_size": 0.005},
                        {"name": "ring", "shape": {"rect": {"r": [0.08, 0.09], "z": [-0.01, 0.01]}}, "material": "nb",
                         "mesh_size": 0.0025},
                        {"name": "cu_ring", "shape": {"rect": {"r": [0.06, 0.07], "z": [0.05, 0.07]}},
                         "material": "copper", "mesh_size": 0.0025}],
            "superconductors": [{"body": "ring", "azimuthal_slit": True}],
            "background": {"type": "uniform", "Bz": float(B0)},
            "pickup": {"type": "azimuthal", "conductor": "ring"},
            "fullwave": {"frequencies": [float(f) for f in freqs]},
            "mesh": _mesh2d(surface=0.005, size=0.05, radius=0.6)}


CORE3D_FREQ = 1.0e7


def biased_core(material: dict | None, *, three_d: bool, freqs=(CORE3D_FREQ,), NI: float = 2.0e4,
                bias: str = "coil", mesh3d: dict | None = None) -> dict:
    """The harness's 3D full-wave geometry (fullwave3d_magnetic) with an annular core and a copper disk inside it, in
    either engine: core r 0.04-0.1, z +-0.15 (``material``; None: vacuum); slit pickup ring r 0.12-0.14, z +-0.03
    (3D: a 4-degree port); disk r 0.05-0.09, z 0.06-0.08 (copper: transparent to the static field, perfectly conducting
    at RF; its surface Gamma is all on the core's side); closed sphere of radius 0.6. ``bias``: "coil" (an azimuthal
    winding r 0.2-0.22, z +-0.1: a poloidal static field, mostly along the ring's readout field in the core) or
    "toroidal" (a winding frame around the core's section: a toroidal static field, across the readout field
    everywhere)."""
    prof = {"core": {"rect": {"r": [0.04, 0.1], "z": [-0.15, 0.15]}},
            "ring": {"rect": {"r": [0.12, 0.14], "z": [-0.03, 0.03]}},
            "disk": {"rect": {"r": [0.05, 0.09], "z": [0.06, 0.08]}}}
    if bias == "coil":
        prof["coil"] = {"rect": {"r": [0.2, 0.22], "z": [-0.1, 0.1]}}
        winding = {"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": float(NI)}
    else:
        prof["coil"] = {"frame": {"r": [0.025, 0.115], "z": [-0.165, 0.165], "thickness": 0.01}}
        winding = {"name": "w", "region": "coil", "type": "poloidal", "ampere_turns": float(NI)}
    mats = {"core": "fe" if material is not None else "vacuum", "coil": "winding", "ring": "nb", "disk": "copper"}
    d = {"schema": SCHEMA, "name": "fw_biased_core",
         "description": "an annular core biased by a winding, read out by a slit superconducting ring, a copper disk in it",
         "windings": [winding],
         "fullwave": {"frequencies": [float(f) for f in freqs], "boundary": "pec"}}
    if material is not None:
        d["materials"] = {"fe": copy.deepcopy(material)}
    names = ("core", "coil", "ring", "disk")
    if three_d:
        regions = []
        for name in names:
            sol = {"revolve": {"profile": prof[name]}}
            if name == "ring":
                sol["revolve"]["angles"] = [2.0, 358.0]
            regions.append({"name": name, "material": mats[name], "solid": sol})
        regions.append({"name": "ring_slit_port", "material": "vacuum",
                        "solid": {"revolve": {"profile": prof["ring"], "angles": [-2.0, 2.0]}}})
        d.update(symmetry="3d", regions=regions, superconductors=[{"body": "ring"}],
                 pickup={"type": "port", "port": "ring_slit_port"},
                 mesh=mesh3d or {"order": 1, "size": 0.1, "surface_size": 0.03, "domain_radius": 0.6})
    else:
        regions = [{"name": n, "material": mats[n], "shape": prof[n], "mesh_size": 0.01 if n == "core" else 0.004}
                   for n in names]
        d.update(regions=regions, superconductors=[{"body": "ring", "azimuthal_slit": True}],
                 pickup={"type": "azimuthal", "conductor": "ring"},
                 mesh=_mesh2d(surface=0.004, size=0.03, radius=0.6))
    return d


def fw2d_coax(material: dict, wd: Path, freqs) -> tuple[dict, dict]:
    """The imported-mesh coaxial line of benchmarks/fw2d_validation.py (a 10-23 mm, 0.3 m, shorted), filled."""
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import fw2d_validation as V
    d, m = V.build("coax", wd, n=(4, 30), termination="pec")
    d["regions"][0]["material"] = "fe"
    d.setdefault("materials", {})["fe"] = copy.deepcopy(material)
    d["fullwave"]["frequencies"] = [float(f) for f in freqs]
    return d, m


# ---------------------------------------------------------------------------------------------------- results
def rows(res) -> list[dict]:
    return res.data["fullwave"]["sweep"]


def Z(row) -> complex:
    return complex(row["Z_re_ohm"], row["Z_im_ohm"])


def Zs(res) -> np.ndarray:
    return np.array([Z(r) for r in rows(res)])


def rel(a, b) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


def max_rel(a, b) -> float:
    a, b = np.asarray(a, complex), np.asarray(b, complex)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def finding_codes(res) -> list[str]:
    return [f.get("code") for f in res.data.get("findings", [])]


def law_codes_in_warnings(res) -> list[str]:
    return [w for w in res.data.get("warnings", []) if w.startswith("law.")]


def debye_fn(mu_s: complex, mu_inf: complex, f_r: float):
    return lambda f, B=0.0: complex(ref.debye(f, mu_s, mu_inf, f_r))


def sphere_interior_B(B0: float) -> float:
    """The FK sphere's interior static field (closed form, N = 1/3): (2/3) mu0 H(B) + B/3 = B0, with the object table's
    law from the object table's reference (through the small-signal reference module)."""
    import small_signal_reference as ssr
    law = ssr.object_table_law(FK_H, FK_B)
    return float(ssr.ellipsoid_state(law, (1 / 3, 1 / 3, 1 / 3), (0.0, 0.0, B0))[2])


def fk_B_of_H(H: float) -> float:
    """B(H) of the object table's law (the object table's reference, through the small-signal reference module)."""
    import small_signal_reference as ssr
    return float(ssr.object_table_law(FK_H, FK_B).B_of_H(H))
