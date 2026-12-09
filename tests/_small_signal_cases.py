"""Designs and measurements for the tests of the small-signal models of the pickup problems and of the inductances of
designs with nonlinear iron (tests/test_small_signal_axi.py, tests/test_small_signal_3d.py,
tests/test_small_signal_grammar.py).

Every geometry is generic (rings, sleeves, spheres, cylinders, a coaxial enclosure) and every law is a literature
closed form sampled into a table, or a legacy form of the design format. The references are in
tests/reference/small_signal_reference.py; the finite-difference reference is computed here from static solves of the
same design (``fd_pickup_2d``, ``fd_pickup_3d``).

Geometries (lengths in m):

* ``ring_core``: a toroidal core (r 0.08-0.12, z +-0.05) inside a toroidal (poloidal-current) bias winding, all inside
  a copper coaxial enclosure read out through a port at its bottom (a poloidal port pickup: its small-signal field is
  toroidal, parallel to the bias). A copper block sits on the core's top face (its lower face has iron on its field
  side). Axisymmetric engine only.
* ``sleeve``: a superconducting ring (major radius 0.1, wire radius 0.004) in a coaxial iron sleeve (outer radius
  0.012) that touches it; the ring is the azimuthal pickup. Bias "parallel": the ring's own static current I0. Bias
  "transverse": a toroidal winding (frame) around the sleeve. 3D: the same profiles revolved, scaled up (wire 0.01,
  sleeve 0.025) for a coarse 3D mesh.
* ``sphere``: an iron sphere (radius 0.02) at the centre of a superconducting pickup ring (radius 0.15) in a uniform
  axial background.
* ``core``: an iron cylinder on the axis (r 0.06, z +-0.1) in a uniform axial background, a superconducting pickup ring
  around its middle (r 0.08-0.09): a non-uniform bias with every orientation between the small signal and the bias.
* ``solenoid``: an iron cylinder (r 0.03, z +-0.1) inside two azimuthal windings (inductance matrix), optionally in a
  uniform background.
* ``unbiased``: an iron ring outside the hole of a toroidal winding (zero static field in the iron), with an azimuthal
  pickup ring: the small-signal permeability at zero bias.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "reference"))
import small_signal_reference as ref  # noqa: E402

MU0 = ref.MU0
SCHEMA = "axionmultiphysics.design/1"

# ------------------------------------------------------------------------------------------------------- laws
# Froehlich-Kennelly M(H) = Ms H / (a + H), Js = mu0 Ms = 2.0 T, initial relative permeability 1e4 (a = Ms/(mu_r - 1))
# (Froehlich 1881; Kennelly 1891), sampled at these H. The rows reach far into saturation (last-row differential
# relative permeability 1.006), so the object table's continuation is its "saturation" blend.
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
# the legacy string table of tests/data/background_nonlinear_axi/sphere_uniform.json
LEGACY_TABLE = {"kind": "iron", "bh": "table", "B": list(ref.LEGACY_TABLE["B"]), "H": list(ref.LEGACY_TABLE["H"])}


def object_law(model: str | None = None, curve: str = "normal", **small_signal) -> dict:
    """An iron material with the object table law of the sampled Froehlich-Kennelly curve. ``model`` (and further
    ``small_signal`` keys) set ``bh.small_signal``; None leaves it out (the default model)."""
    bh = {"law": "table", "H_A_m": list(FK_H), "B_T": list(FK_B), "curve": curve, "source": FK_SOURCE}
    if model is not None or small_signal:
        ss = {} if model is None else {"model": model}
        ss.update(small_signal)
        bh["small_signal"] = ss
    return {"kind": "iron", "bh": bh}


# One law of each class of the other object kinds (illustrative parameters, from examples/materials/): a saturating
# family, a law cut where its permeability reaches vacuum's, a smooth knee, an expression, a temperature family and an
# effective (amplitude) curve.
_FK = {"law": "froehlich_kennelly", "Js_T": 2.0, "mu_r_initial": 1.0e4}
LAW_KINDS = {
    "froehlich_kennelly": _FK,
    "brauer": {"law": "brauer", "k1_m_H": 30.0, "k2_1_T2": 2.0, "k3_m_H": 120.0},
    "smooth_knee": {"law": "smooth_knee", "mu_r": 1000.0, "B_sat_T": 1.6, "knee_width_T": 0.1},
    "expression": {"law": "expression", "of": ["B_mag"], "gives": "nu_m_H", "expr": "k1*exp(k2*B_mag^2) + k3",
                   "parameters": {"k1": 30, "k2": 2, "k3": 120}, "range": {"B_mag": [0, 2.2]}},
    "temperature": {"law": "temperature", "at_T_K": 50.0,
                    "curves": [dict(_FK, T_K=4.2), dict(_FK, Js_T=1.9, T_K=77.0)]},
    "effective": {"law": "effective", "method": "first_harmonic", "sinusoidal": "H",
                  "of_law": {"law": "tanh", "Js_T": 1.8, "mu_r_initial": 5000.0}, "range": {"B_mag": [0, 2.5]}},
}


def kind_law(kind: str, curve: str | None = "normal", member_curves=None, **small_signal) -> dict:
    """An iron material with the law LAW_KINDS[kind]; ``curve`` on the law (on each member of the temperature family,
    or ``member_curves`` one per member; not on an effective curve, which has none); ``small_signal`` keys."""
    bh = copy.deepcopy(LAW_KINDS[kind])
    if kind == "temperature":
        for c, mc in zip(bh["curves"], member_curves or [curve] * len(bh["curves"])):
            if mc is not None:
                c["curve"] = mc
    elif kind != "effective" and curve is not None:
        bh["curve"] = curve
    if small_signal:
        bh["small_signal"] = dict(small_signal)
    return {"kind": "iron", "bh": bh}


# A table on Rayleigh's law of the initial curve, B = mu0 (mu_i H + eta H^2) with mu_i 200 and eta 25 m/A (constants of
# the order of iron's; Bozorth, Ferromagnetism, 1951, ch. 18), up to H = 80 A/m, then rows to saturation. Its slope
# leaves the initial (reversible) permeability far below 1 % of its saturation polarization: mu_i + 2 eta H is five
# times mu_i at 0.012 T.
RAYLEIGH_MU_I, RAYLEIGH_ETA = 200.0, 25.0
RAYLEIGH_H = [0.0, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 200.0, 500.0, 2000.0, 1.0e4, 1.0e5]
RAYLEIGH_B = ([MU0 * (RAYLEIGH_MU_I * h + RAYLEIGH_ETA * h * h) for h in RAYLEIGH_H[:11]] +
              [0.9, 1.3, 1.6, 1.8, 2.1])


def rayleigh_law(curve: str = "initial") -> dict:
    """An iron material with the object table law of the Rayleigh-like initial curve above."""
    return {"kind": "iron", "bh": {"law": "table", "H_A_m": list(RAYLEIGH_H), "B_T": list(RAYLEIGH_B), "curve": curve,
                                   "source": "Rayleigh's law, mu_i 200, eta 25 m/A, to 80 A/m; then saturating rows"}}


def rayleigh_slope_mu_r(B: float) -> float:
    """Rayleigh's closed-form differential relative permeability mu_i + 2 eta H at the flux density B."""
    H = (-RAYLEIGH_MU_I + math.sqrt(RAYLEIGH_MU_I ** 2 + 4.0 * RAYLEIGH_ETA * B / MU0)) / (2.0 * RAYLEIGH_ETA)
    return RAYLEIGH_MU_I + 2.0 * RAYLEIGH_ETA * H


def linear(mu_r: float) -> dict:
    return {"kind": "linear", "mu_r": float(mu_r)}


VACUUM = linear(1.0)


def law_of(material: dict) -> ref.ScalarLaw:
    """The reference law of a material of this module."""
    bh = material.get("bh")
    if isinstance(bh, dict):
        return ref.object_table_law(bh["H_A_m"], bh["B_T"])
    return ref.legacy_law(material)


# ------------------------------------------------------------------------------------------------- geometry
def _mesh2d(surface=0.005, size=0.05, radius=0.6):
    return {"order": 2, "size": size, "surface_size": surface, "domain_radius": radius}


RING_CORE = {"r": [0.08, 0.12], "z": [-0.05, 0.05]}


def ring_core(material: dict, NI: float, *, block: bool = True, B0: float = 0.0) -> dict:
    """Toroidal core, toroidal bias winding of NI ampere-turns, copper coax with a poloidal readout port. B0: a uniform
    axial background (a poloidal bias, transverse to the port's toroidal small signal)."""
    regions = [
        {"name": "coax", "shape": {"union": [{"rect": {"r": [0.05, 0.06], "z": [-0.15, 0.16]}},
                                             {"rect": {"r": [0.2, 0.21], "z": [-0.15, 0.16]}},
                                             {"rect": {"r": [0.06, 0.2], "z": [0.15, 0.16]}}]},
         "material": "copper", "mesh_size": 0.005},
        {"name": "port", "shape": {"rect": {"r": [0.06, 0.2], "z": [-0.15, -0.14]}}, "material": "vacuum"},
        {"name": "bias_winding", "shape": {"frame": {"r": [0.07, 0.13], "z": [-0.07, 0.07], "thickness": 0.005}},
         "material": "winding", "mesh_size": 0.005},
        {"name": "core", "shape": {"rect": copy.deepcopy(RING_CORE)}, "material": "fe", "mesh_size": 0.004,
         "surface_size": 0.004},
    ]
    if block:
        regions.append({"name": "block", "shape": {"rect": {"r": [0.095, 0.105], "z": [0.05, 0.056]}},
                        "material": "copper", "mesh_size": 0.002, "surface_size": 0.002})
    return {"schema": SCHEMA, "name": "small_signal_ring_core",
            "description": "a toroidal core biased by a toroidal winding, read out by a coaxial port (small signal "
                           "parallel to the bias)",
            "materials": {"fe": copy.deepcopy(material)}, "regions": regions,
            "windings": [{"name": "bias", "region": "bias_winding", "type": "poloidal", "ampere_turns": float(NI)}],
            "pickup": {"type": "poloidal", "port": "port", "inside_point": [0.17, 0.0]},
            "mesh": _mesh2d()} | ({"background": {"type": "uniform", "Bz": float(B0)}} if B0 else {})


def ring_core_NI(H_mid: float) -> float:
    """Ampere-turns for the bias H_mid at the core's mid radius 0.1 m."""
    return 2 * math.pi * 0.1 * H_mid


SLEEVE_2D = {"R": 0.1, "rho_w": 0.004, "rho_i": 0.012}
SLEEVE_3D = {"R": 0.1, "rho_w": 0.01, "rho_i": 0.025}


def sleeve(material: dict, *, I0: float = 0.0, NI: float = 0.0, dims=None, three_d: bool = False,
           wire_current: float | None = None, square: bool | None = None) -> dict:
    """A superconducting ring in a coaxial iron sleeve. I0: the ring's static net current (parallel bias); NI: a
    toroidal winding around the sleeve (transverse bias). ``wire_current`` overrides the ring's static net current
    (the finite-difference solves). ``square``: square cross-sections (half-sides rho_w, rho_i) in place of disks;
    the default in 3D, where the mesher cannot mesh the periodic surfaces of the revolved disks ("Impossible to mesh
    periodic surface", measured on the base tree)."""
    g = dims or (SLEEVE_3D if three_d else SLEEVE_2D)
    square = three_d if square is None else square
    R, rw, ri = g["R"], g["rho_w"], g["rho_i"]
    hw, hs = (0.0025, 0.005) if three_d else (0.0008, 0.0015)
    def placed(region: dict, profile: dict) -> dict:
        if three_d:
            region["solid"] = {"revolve": {"profile": profile}}
            region.pop("mesh_size", None)
        else:
            region["shape"] = profile
        return region

    if square:
        disk = lambda a: {"rect": {"r": [R - a, R + a], "z": [-a, a]}}  # noqa: E731
    else:
        disk = lambda radius: {"disk": {"center": [R, 0.0], "radius": radius}}  # noqa: E731
    regions = [placed({"name": "sleeve", "material": "fe", "mesh_size": hs, "surface_size": hs}, disk(ri)),
               placed({"name": "wire", "material": "nb", "mesh_size": hw, "surface_size": hw}, disk(rw))]
    d = {"schema": SCHEMA, "name": "small_signal_sleeve",
         "description": "a superconducting ring in a coaxial iron sleeve (small-signal models)",
         "materials": {"fe": copy.deepcopy(material)}, "regions": regions,
         "superconductors": [], "pickup": {"type": "azimuthal", "conductor": "wire"}}
    current = I0 if wire_current is None else wire_current
    if current != 0.0:
        d["superconductors"].append({"body": "wire", "azimuthal": {"net_current": float(current)}})
    if NI != 0.0:
        gap = 0.4 * (ri - rw) if not three_d else 0.006
        t = 0.002 if not three_d else 0.006
        frame = {"frame": {"r": [R - ri - gap - t, R + ri + gap + t], "z": [-ri - gap - t, ri + gap + t],
                           "thickness": t}}
        d["regions"].insert(0, placed({"name": "bias_winding", "material": "winding", "mesh_size": t,
                                       "surface_size": t}, frame))
        d["windings"] = [{"name": "bias", "region": "bias_winding", "type": "poloidal", "ampere_turns": float(NI)}]
    if not d["superconductors"]:
        del d["superconductors"]
    if three_d:
        d["symmetry"] = "3d"
        d["mesh"] = {"order": 1, "size": 0.05, "surface_size": 0.01}
    else:
        d["mesh"] = _mesh2d(surface=0.002, size=0.03, radius=0.4)
    return d


def sleeve_I0(H_mid: float, dims=SLEEVE_2D) -> float:
    """The ring's static current that gives H_mid at the middle of the sleeve (rho = (rho_w + rho_i)/2)."""
    return 2 * math.pi * 0.5 * (dims["rho_w"] + dims["rho_i"]) * H_mid


def sleeve_NI(H_mid: float, dims=SLEEVE_2D) -> float:
    return 2 * math.pi * dims["R"] * H_mid


SPHERE = {"a": 0.02, "R": 0.15}


def sphere(material: dict, B0: float, *, three_d: bool = False, ring_current: float | None = None,
           order: int = 1, h: float = 0.006) -> dict:
    """``order``, ``h``: the 3D mesh's element order and the size in the sphere."""
    a = SPHERE["a"]
    ring = {"rect": {"r": [0.15, 0.155], "z": [-0.005, 0.005]}}
    if three_d:
        ball = {"name": "ball", "solid": {"sphere": {"center": [0.0, 0.0, 0.0], "radius": a}}, "material": "fe",
                "mesh_size": h, "surface_size": h}
        rg = {"name": "ring", "solid": {"revolve": {"profile": ring}}, "material": "nb", "surface_size": 0.005}
        mesh = {"order": order, "size": 0.08, "surface_size": 0.02}
    else:
        ball = {"name": "ball", "shape": {"contour": {"start": [0.0, -a], "segments": [
            {"ellipse": {"center": [0.0, 0.0], "axes": [a, a], "t": [-math.pi / 2, math.pi / 2]}},
            {"line": [0.0, -a]}]}}, "material": "fe", "mesh_size": 0.002, "surface_size": 0.002}
        rg = {"name": "ring", "shape": ring, "material": "nb", "mesh_size": 0.0025, "surface_size": 0.0025}
        mesh = _mesh2d(surface=0.005, size=0.05, radius=0.5)
    d = {"schema": SCHEMA, "name": "small_signal_sphere",
         "description": "an iron sphere at the centre of a superconducting pickup ring in a uniform background",
         "materials": {"fe": copy.deepcopy(material)}, "regions": [ball, rg],
         "background": {"type": "uniform", "Bz": float(B0)},
         "pickup": {"type": "azimuthal", "conductor": "ring"}, "mesh": mesh}
    if three_d:
        d["symmetry"] = "3d"
    if ring_current is not None:
        d["superconductors"] = [{"body": "ring", "azimuthal": {"net_current": float(ring_current)}}]
    return d


def core(material: dict, B0: float, *, three_d: bool = False, ring_current: float | None = None,
         cu_ring: bool = False) -> dict:
    """``cu_ring``: a copper ring on the core's outer face (iron on the field side of its inner face; Gamma). A
    copper ring is a body of the pickup problem but not of the static one, so it is left out of the FD designs."""
    prof_core = {"rect": {"r": [0.0, 0.06], "z": [-0.1, 0.1]}}
    prof_ring = {"rect": {"r": [0.08, 0.09], "z": [-0.01, 0.01]}}
    prof_cu = {"rect": {"r": [0.06, 0.07], "z": [0.05, 0.07]}}
    if three_d:
        regions = [{"name": "core", "solid": {"revolve": {"profile": prof_core}}, "material": "fe"},
                   {"name": "ring", "solid": {"revolve": {"profile": prof_ring}}, "material": "nb",
                    "surface_size": 0.01}]
        if cu_ring:
            regions.append({"name": "cu_ring", "solid": {"revolve": {"profile": prof_cu}}, "material": "copper",
                            "surface_size": 0.01})
        mesh = {"order": 1, "size": 0.1, "surface_size": 0.02}
    else:
        regions = [{"name": "core", "shape": prof_core, "material": "fe", "mesh_size": 0.005, "surface_size": 0.005},
                   {"name": "ring", "shape": prof_ring, "material": "nb", "mesh_size": 0.0025}]
        if cu_ring:
            regions.append({"name": "cu_ring", "shape": prof_cu, "material": "copper", "mesh_size": 0.0025})
        mesh = _mesh2d(surface=0.005, size=0.05, radius=0.6)
    d = {"schema": SCHEMA, "name": "small_signal_core",
         "description": "an iron cylinder in a uniform axial background with a superconducting pickup ring",
         "materials": {"fe": copy.deepcopy(material)}, "regions": regions,
         "background": {"type": "uniform", "Bz": float(B0)},
         "pickup": {"type": "azimuthal", "conductor": "ring"}, "mesh": mesh}
    if three_d:
        d["symmetry"] = "3d"
    if ring_current is not None:
        d["superconductors"] = [{"body": "ring", "azimuthal": {"net_current": float(ring_current)}}]
    return d


def solenoid(material: dict, NI1: float, NI2: float, *, B0: float = 0.0, three_d: bool = False,
             w1_circuit: tuple | None = None) -> dict:
    """``w1_circuit`` = (turns, current): w1 is driven through a current circuit (its ampere-turns turns x current)."""
    prof = {"core": {"rect": {"r": [0.0, 0.03], "z": [-0.1, 0.1]}},
            "w1": {"rect": {"r": [0.04, 0.05], "z": [-0.08, -0.002]}},
            "w2": {"rect": {"r": [0.04, 0.05], "z": [0.002, 0.08]}}}
    regions = []
    for name, p in prof.items():
        r = {"name": name, "material": "fe" if name == "core" else "winding"}
        if three_d:
            r.update({"solid": {"revolve": {"profile": p}}, "surface_size": 0.01})
        else:
            r.update({"shape": p, "mesh_size": 0.003, "surface_size": 0.003})
        regions.append(r)
    d = {"schema": SCHEMA, "name": "small_signal_solenoid",
         "description": "an iron cylinder inside two azimuthal windings (incremental and apparent inductance)",
         "materials": {"fe": copy.deepcopy(material)}, "regions": regions,
         "windings": [{"name": "w1", "region": "w1", "type": "azimuthal", "ampere_turns": float(NI1)},
                      {"name": "w2", "region": "w2", "type": "azimuthal", "ampere_turns": float(NI2)}],
         "mesh": {"order": 1, "size": 0.1, "surface_size": 0.02} if three_d else _mesh2d(surface=0.004, radius=0.5)}
    if B0:
        d["background"] = {"type": "uniform", "Bz": float(B0)}
    if w1_circuit is not None:
        turns, current = w1_circuit
        d["circuits"] = [{"name": "drive", "type": "current", "current": float(current)}]
        w1 = d["windings"][0]
        w1.pop("ampere_turns")
        w1.update({"circuit": "drive", "turns": float(turns)})
    if three_d:
        d["symmetry"] = "3d"
    return d


def toroid(material: dict, NI: float, *, three_d: bool = False) -> dict:
    """The ring core of ``ring_core`` inside its toroidal (poloidal-current) winding alone: no coaxial enclosure, no
    pickup (the inductance of a poloidal winding in both engines)."""
    prof = {"core": {"rect": copy.deepcopy(RING_CORE)},
            "bias_winding": {"frame": {"r": [0.07, 0.13], "z": [-0.07, 0.07], "thickness": 0.005}}}
    regions = []
    for name, p in prof.items():
        r = {"name": name, "material": "fe" if name == "core" else "winding"}
        if three_d:
            r.update({"solid": {"revolve": {"profile": p}}, "surface_size": 0.01})
        else:
            r.update({"shape": p, "mesh_size": 0.004, "surface_size": 0.004})
        regions.append(r)
    d = {"schema": SCHEMA, "name": "small_signal_toroid",
         "description": "a toroidal core inside a toroidal winding (the inductance of a poloidal winding)",
         "materials": {"fe": copy.deepcopy(material)}, "regions": regions,
         "windings": [{"name": "bias", "region": "bias_winding", "type": "poloidal", "ampere_turns": float(NI)}],
         "mesh": {"order": 1, "size": 0.1, "surface_size": 0.02} if three_d else _mesh2d(radius=0.5)}
    if three_d:
        d["symmetry"] = "3d"
    return d


def unbiased(material: dict) -> dict:
    """Iron ring outside the hole of a toroidal winding (the toroidal field is zero outside its hole), with a pickup
    ring: the iron carries no static field."""
    return {"schema": SCHEMA, "name": "small_signal_unbiased",
            "description": "unbiased iron next to a pickup ring",
            "materials": {"fe": copy.deepcopy(material)},
            "regions": [{"name": "toroid", "shape": {"frame": {"r": [0.3, 0.4], "z": [-0.05, 0.05],
                                                                "thickness": 0.01}}, "material": "winding"},
                        {"name": "iron", "shape": {"rect": {"r": [0.1, 0.13], "z": [-0.02, 0.02]}}, "material": "fe",
                         "mesh_size": 0.003, "surface_size": 0.003},
                        {"name": "ring", "shape": {"rect": {"r": [0.15, 0.155], "z": [-0.005, 0.005]}},
                         "material": "nb", "mesh_size": 0.0025}],
            "windings": [{"name": "toroid", "region": "toroid", "type": "poloidal", "ampere_turns": 1000.0}],
            "pickup": {"type": "azimuthal", "conductor": "ring"}, "mesh": _mesh2d(radius=0.8)}


# -------------------------------------------------------------------------------------------------- results
def pickup(res) -> dict:
    return res.data["pickup"]


def gamma(res, body: str) -> float:
    return float(res.data["pickup"]["losses"]["surfaces"][body]["Gamma"])


def finding_codes(res) -> list[str]:
    return [f.get("code") for f in res.data.get("findings", [])]


def body_flux_2d(res, name: str) -> float:
    """Static flux through the azimuthal loop of the superconducting body `name` (axisymmetric engine)."""
    for b in res.data["static"]["poloidal"]["bodies"]:
        if name in b["names"]:
            return float(b["flux_Wb"])
    raise KeyError(name)


def body_fluxoid_3d(res, name: str) -> float:
    """Static fluxoid of the loop about the z axis of the superconducting body `name` (3D engine)."""
    for b in res.data["static"]["bodies"]:
        if name in b["names"]:
            gens = [g for g in b["generators"] if abs(g.get("azimuthal_period", 0)) > 0.5]
            assert len(gens) == 1, b
            return float(gens[0]["fluxoid_coefficient"])
    raise KeyError(name)


def fd_pickup(solve, make, I_static: float, delta: float, flux) -> dict:
    """The incremental self-inductance of a superconducting body about the static state where it carries I_static:
    central differences of its static flux linkage between static solves at I_static +- delta (and +- delta/2 for
    the Richardson estimate of the truncation). ``make(current)`` builds the design with that static net current;
    ``solve`` solves it; ``flux(res)`` reads the linkage."""
    f = {s: flux(solve(make(I_static + s * delta))) for s in (-1.0, -0.5, 0.5, 1.0)}
    L1 = (f[1.0] - f[-1.0]) / (2 * delta)
    L2 = (f[0.5] - f[-0.5]) / delta
    return {"L_H": (4 * L2 - L1) / 3, "L_central_H": L2, "truncation_estimate": abs(L2 - L1) / 3 / abs(L2)}


def rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


def magnitudes(res, region: str) -> dict:
    """Largest |B_tot| of a region (fields.by_region_T, as reported)."""
    return res.data.get("fields", {}).get("by_region_T", {}).get(region)


def sphere_interior(material: dict, B0: float) -> dict:
    """The sphere's interior bias (closed form, N = 1/3) and its incremental relative permeabilities."""
    law = law_of(material)
    B_in = ref.ellipsoid_state(law, (1 / 3, 1 / 3, 1 / 3), (0.0, 0.0, B0))[2]
    mu = ref.incremental_mu_r(law, B_in)
    return {"B_in_T": float(B_in), "mu_r_parallel": mu["parallel"], "mu_r_transverse": mu["transverse"]}


def np_rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))
