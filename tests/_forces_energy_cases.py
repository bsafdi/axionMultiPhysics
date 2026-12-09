"""Designs, solves and readers for the tests of magnetic energies, co-energies, interaction potentials, forces at
contacts and magnetic loads in the mechanics (tests/test_forces_energy_axi.py, tests/test_forces_energy_3d.py,
tests/test_magnetic_loads_mechanics.py).

The designs are tests/data/forces_energy/cases.json (written by its make_cases.py before any run). The references are
independent of the engine: benchmarks/force_energy_reference.py (closed forms, and the dual scalar-potential solver of
benchmarks/nonlinear_shell_solver.py) and its record benchmarks/records/force_energy_reference.json.

The outputs read here are the engine's contract for these quantities:

* 2D: `static.poloidal.interaction_potential_J` and `.interaction_potential_parts` (`exterior_J`,
  `superconductors_J`) with a background; `static.poloidal.coenergy_J` and `static.toroidal.coenergy_J` without one;
  `forces["iron:<region>"]` / `forces["magnetic:<region>"]` with `Fz_N` (vacuum faces plus contact faces), `method`
  and `contact` ({neighbour: {`Fz_N`, `length_m`, `Ht_jump_relative`}}).
* 3D: `static.interaction_potential_J`, `static.interaction_potential_parts`, `static.coenergy_J`;
  `static.forces.magnetic_materials[<region>]` with `F_N`, `method`, `contact` ({neighbour: {`F_N`, `area_m2`,
  `Ht_jump_relative`}}).
* Mechanics: `mechanics.magnetic_traction_bodies` (2D and 3D) and the existing resultants and reactions.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "forces_energy"
RECORD = ROOT / "benchmarks" / "records" / "force_energy_reference.json"
sys.path.insert(0, str(ROOT / "benchmarks"))
import force_energy_reference as fer  # noqa: F401 (re-exported to the tests)
import nonlinear_magnetic_reference as nmr

MU0 = nmr.MU0
_spec = importlib.util.spec_from_file_location("forces_energy_make_cases", DATA / "make_cases.py")
_mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mc)

_CASES = None
_RECORD = None


def cases() -> dict:
    global _CASES
    if _CASES is None:
        _CASES = json.loads((DATA / "cases.json").read_text("utf-8"))
    return _CASES


def record() -> dict:
    global _RECORD
    if _RECORD is None:
        _RECORD = json.loads(RECORD.read_text("utf-8"))
    return _RECORD


def expand_background(d: dict) -> dict:
    bg = d.get("background")
    if isinstance(bg, dict) and bg.get("recipe") == "gradient":
        d["background"] = _mc.expand_gradient(bg)
    return d


def params(cid: str) -> dict:
    return cases()[cid]["params"]


def design(cid: str, B0: float | None = None) -> dict:
    """The design of case `cid`; with B0, the gradient background's uniform part replaced (the same mesh: a rigid
    shift of the device along z by (B0 - B0_case) / G)."""
    d = copy.deepcopy(cases()[cid]["design"])
    if B0 is not None:
        bg = d["background"]
        if bg.get("recipe") == "gradient":
            bg["B0"] = float(B0)
        elif bg.get("type") == "uniform":
            bg["Bz"] = float(B0)
        else:
            raise ValueError("B0 override needs a gradient recipe or a uniform background")
    return expand_background(d)


def solve(axmp, cid: str, tmp_path, B0: float | None = None, ranks: int | None = None, tag: str = ""):
    name = cid + (f"_B0_{B0:.6g}" if B0 is not None else "") + tag
    kw = {"verbose": 0}
    if ranks:
        kw["mpi_ranks"] = ranks
    return axmp.Design(design(cid, B0)).solve(str(tmp_path / name), **kw)


# --------------------------------------------------------------------------------------------- readers
def poloidal(res) -> dict:
    return res.data["static"]["poloidal"]


def static3d(res) -> dict:
    return res.data["static"]


def pi_c(res, three_d: bool = False) -> float:
    st = static3d(res) if three_d else poloidal(res)
    v = st["interaction_potential_J"]
    assert isinstance(v, float) and math.isfinite(v), v
    return v


def pi_parts(res, three_d: bool = False) -> dict:
    st = static3d(res) if three_d else poloidal(res)
    return st["interaction_potential_parts"]


def circuit_2d(res, name: str = "c") -> dict:
    """A circuit's record of the axisymmetric engine (static.poloidal.solver.circuits)."""
    return {c["name"]: c for c in res.data["static"]["poloidal"]["solver"]["circuits"]}[name]


def magnetic_force_2d(res, region: str) -> dict:
    f = res.data["forces"]
    for k in ("iron:" + region, "magnetic:" + region):
        if k in f:
            return f[k]
    raise KeyError(region, sorted(f))


def magnetic_force_3d(res, region: str) -> dict:
    return res.data["static"]["forces"]["magnetic_materials"][region]


def sc_force_2d(res, body: str) -> float:
    return res.data["forces"]["superconductor:" + body]["Fz_N"]


def sc_force_3d(res, body: str) -> list:
    return res.data["static"]["forces"]["superconductors"][body]["F_N"]


def rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


# --------------------------------------------------------------------------------------------- references
def ref_nonlinear_gradient(law: str, B0: float) -> dict:
    for r in record()["nonlinear_sphere_gradient"]:
        if r["law"] == law and abs(r["B0_T"] - B0) < 1e-12:
            return r
    raise KeyError((law, B0))


def ref_linear_gradient(mu_r: float, B0: float) -> dict:
    for r in record()["linear_sphere_gradient"]:
        if r["mu_r"] == mu_r and abs(r["beta"]["1"] - B0) < 1e-12:
            return r
    raise KeyError((mu_r, B0))


def ref_sphere_gradient(law: str, B0: float) -> dict:
    """{interaction_potential_J, Fz_N, (superconductor_part_J)} of the 2D/3D sphere cases (a = 0.1, G = 0.5)."""
    if law in ("knee", "table"):
        return ref_nonlinear_gradient(law, B0)
    return ref_linear_gradient(10.0 if law == "linear10" else 0.0, B0)


def ref_knee_uniform(B0: float) -> dict:
    for r in record()["knee_sphere_uniform"]:
        if abs(r["B0_T"] - B0) < 1e-9:
            return r
    raise KeyError(B0)


def ref_split(B0: float) -> dict:
    for r in record()["split_sphere_knee"]:
        if abs(r["B0_T"] - B0) < 1e-12:
            return r
    raise KeyError(B0)
