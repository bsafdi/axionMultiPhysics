"""Designs and helpers for the tests of the static Newton solves' robustness and reporting
(tests/test_newton_robustness.py, tests/test_newton_robustness_3d.py, tests/test_nonconverged_consumers.py).

The designs are built here from the case files of the background-and-iron tests (tests/data/background_nonlinear_axi,
tests/data/background_nonlinear_3d), from the G0 designs (tests/g0/designs) and from one new generic case, a thin
spherical shell of a soft material with an initial relative permeability of about 5e4 (thickness / radius = 1e-2),
whose law is a tabulated Frohlich-Kennelly curve (smooth; the legacy table law interpolates it with monotone cubics):

    B(H) = mu0 H + J_s H / (H_k + H),   J_s = 1.5 T,   H_k = J_s / (mu0 (mu_r0 - 1)),   mu_r0 = 5e4

(Frohlich 1881, Kennelly 1891). Its
initial slope is mu0 mu_r0, it reaches J_s + mu0 H for H >> H_k, and beyond the last tabulated point (H = 4.2e4 H_k,
B = 2.76 T) the table continues with slope 1/mu0, which is the curve's own asymptote. Nothing here is specific to an
application.
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "tests"))
import nonlinear_magnetic_reference as nmr  # noqa: E402

MU0 = nmr.MU0
R_AXIS = 1e-6

# the reasons a static Newton solve ends with (static.nonlinear.reason)
REASONS = ("line_search_collapsed", "iteration_cap", "linear_solve_failed", "law_out_of_range",
           "continuation_step_underflow", "law_not_finite")
# the automatic continuation's constants (docs/design_format.md, "Stages and continuation")
FIRST_STEP = 0.5
MIN_STEP = 2.0 ** -10
PROGRESS_RESIDUAL = 1e-4   # a capped first stage at or below this relative residual is extended once
# the gauge refresh's target: the threshold of the gauge-bias record (benchmarks/records/gauge_bias_3d.json)
GAUGE_TARGET = 1e-7        # designs without a background: the stop on a stage's B change
GAUGE_THRESHOLD = 1e-6     # the static.gauge_bias threshold, and the stop of designs with a background
# the first warning of a solve that did not converge, and the note of one that converged through continuation
NOT_CONVERGED_PREFIX = "nonlinear static solve not converged ({reason})"
CONTINUATION_NOTE = "nonlinear static solve: converged through continuation"
# the test hook of the static Newton solves (both engines)
FAULT = "AXMP_TEST_NEWTON_FAULT"
HOOK_NOTE = "test hook AXMP_TEST_NEWTON_FAULT="   # the warning of a solve under the hook


# ------------------------------------------------------------------------------------------------------ documents
def with_solver(doc: dict, **static) -> dict:
    """A copy of `doc` with "solver": {"static": static}."""
    d = copy.deepcopy(doc)
    d["solver"] = {"static": copy.deepcopy(static)}
    return d


def no_continuation() -> dict:
    """The explicit schedule of one stage at the full drive: continuation off."""
    return {"scale": "sources", "factors": [1.0]}


# ---------------------------------------------------------------------------------------- the smooth soft law
JS_T = 1.5
MU_R0 = 5e4
H_K = JS_T / (MU0 * (MU_R0 - 1.0))
H_OVER_HK = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 35.0, 60.0, 100.0,
             200.0, 500.0, 1e3, 3e3, 1e4, 4.2e4]


def frohlich_B(H: float) -> float:
    return MU0 * H + JS_T * H / (H_K + H)


def soft_material() -> dict:
    H = [H_K * x for x in H_OVER_HK]
    return {"kind": "iron", "bh": "table", "B": [frohlich_B(h) for h in H], "H": H}


# ------------------------------------------------------------------------------------------- the thin shell (2D)
SHELL_A, SHELL_B = 0.099, 0.1          # inner and outer radius, m (thickness / radius = 1e-2)
SHELL_WALL_H = 5e-4                    # element size in the wall: two order-2 elements across it
GRADIENT_LENGTH = 0.2                  # dBz/dz = B0 / GRADIENT_LENGTH: B_z changes by +-50 % across the shell
DRIVES = {"far_below": 1e-4, "knee": 7e-3, "deep": 1.0}   # B0, T: wall field about 150 B0 below saturation
SHELL_POINTS = {"cavity_centre": (R_AXIS, 0.0), "cavity_plus": (R_AXIS, 0.04), "cavity_minus": (R_AXIS, -0.04),
                "cavity_side": (0.05, 0.0), "wall_equator": (0.0995, 0.0), "wall_pole": (R_AXIS, 0.0995),
                "outside_equator": (0.2, 0.0), "outside_axis": (R_AXIS, 0.2)}


def _half_disc(r: float) -> dict:
    return {"contour": {"start": [0.0, -r], "segments": [
        {"ellipse": {"center": [0.0, 0.0], "axes": [r, r], "t": [-math.pi / 2, math.pi / 2]}},
        {"line": [0.0, -r]}]}}


def shell_background(kind: str, B0: float) -> dict:
    if kind == "uniform":
        return {"type": "uniform", "Bz": float(B0)}
    assert kind == "gradient", kind
    r_nodes = [0.05 * i for i in range(13)]            # covers the meshed domain (radius 0.5 m) with a margin
    z_nodes = [-0.6 + 0.05 * i for i in range(25)]
    bg = nmr.Background.gradient(float(B0), float(B0) / GRADIENT_LENGTH)
    out = bg.grid(r_nodes, z_nodes)
    out["interpolation"] = "hermite"
    return out


def thin_shell_design(background: str, B0: float) -> dict:
    """The thin shell of the soft law in a uniform or gradient background (background-only drive)."""
    return {
        "schema": "axionmultiphysics.design/1",
        "name": f"thin_shell_{background}",
        "description": "a thin spherical shell (thickness / radius 1e-2) of a soft material of initial relative "
                       "permeability about 5e4 in a background field",
        "materials": {"soft": soft_material()},
        "regions": [
            {"name": "shell", "shape": {"difference": [_half_disc(SHELL_B), _half_disc(SHELL_A)]},
             "material": "soft", "mesh_size": SHELL_WALL_H, "surface_size": SHELL_WALL_H},
            {"name": "cavity", "shape": _half_disc(SHELL_A), "material": "vacuum", "mesh_size": 0.01},
        ],
        "background": shell_background(background, B0),
        "mesh": {"order": 2, "size": 0.05, "surface_size": 0.01, "domain_radius": 0.5},
    }


# ------------------------------------------------------------------------- the background-and-iron cases, the G0 designs
def axi_case(name: str) -> dict:
    return json.loads((ROOT / "tests" / "data" / "background_nonlinear_axi" / f"{name}.json").read_text("utf-8"))


def axi_sphere(material: str, B0: float, h: float = 0.02) -> dict:
    """The solid sphere of radius 0.1 m (knee: mu_r 1000, B_sat 2 T; or the table law) in a uniform background."""
    import _axi_background_cases as AC
    return AC.sphere_design(material, B0, h)


def axi_sphere_reference(material: str, B0: float) -> dict:
    import _axi_background_cases as AC
    return AC.sphere_reference(material, B0)


def axi_circuit_background() -> dict:
    return copy.deepcopy(axi_case("circuit_background")["design"])


def nested_shells() -> dict:
    """Two nested spherical shells (0.08-0.09 m and 0.14-0.15 m) of a knee law (mu_r 5e4) in a uniform 0.05 T: the
    gauge-bias record's two_shells_mu5e4 (benchmarks/gauge_bias_3d.py), shielding about 6e6."""
    import gauge_bias_3d as GB
    d = GB.shell_design(5e4, (0.0, 0.0, 0.0), shells=GB.TWO)
    d.pop("solver", None)
    return d


def g0_design(name: str) -> dict:
    return json.loads((ROOT / "tests" / "g0" / "designs" / f"{name}.json").read_text("utf-8"))


_CASES_3D: dict | None = None


def case_3d(cid: str) -> dict:
    """A design of tests/data/background_nonlinear_3d/cases.json (uniform backgrounds only are used here)."""
    global _CASES_3D
    if _CASES_3D is None:
        _CASES_3D = json.loads((ROOT / "tests" / "data" / "background_nonlinear_3d" / "cases.json").read_text())["cases"]
    c = _CASES_3D[cid]
    assert "coil" not in c["params"], cid  # grid backgrounds of these cases are built by tests/test_background_nonlinear_3d.py
    return copy.deepcopy(c["design"])


# ---------------------------------------------------------------------------------------------------- results
def nonlinear(res) -> dict:
    data = res.data if hasattr(res, "data") else res
    return data["static"]["nonlinear"]


def sample_axi(res, points: dict) -> dict:
    keys = list(points)
    s = res.sample([points[k][0] for k in keys], [points[k][1] for k in keys])
    return {k: (float(s["Br"][i]), float(s["Bz"][i])) for i, k in enumerate(keys)}


def sample_3d(res, points: dict) -> dict:
    keys = list(points)
    s = res.sample([points[k][0] for k in keys], [points[k][1] for k in keys], [points[k][2] for k in keys])
    return {k: (float(s["Bx"][i]), float(s["By"][i]), float(s["Bz"][i])) for i, k in enumerate(keys)}


def largest_difference(a: dict, b: dict) -> float:
    """Largest vector difference over the points, relative to the largest field among them (absolute control)."""
    scale = max(math.sqrt(sum(x * x for x in v)) for v in b.values())
    worst = max(math.sqrt(sum((x - y) ** 2 for x, y in zip(a[k], b[k]))) for k in b)
    return worst / max(scale, 1e-300)


def largest_relative_difference(a: dict, b: dict) -> float:
    """Largest vector difference over the points, each relative to that point's field (the gauge script's bias)."""
    worst = 0.0
    for k in b:
        nb = math.sqrt(sum(x * x for x in b[k]))
        worst = max(worst, math.sqrt(sum((x - y) ** 2 for x, y in zip(a[k], b[k]))) / max(nb, 1e-300))
    return worst


def replay_schedule(steps: list[dict], first_step: float = FIRST_STEP, min_step: float = MIN_STEP,
                    progress: float = PROGRESS_RESIDUAL):
    """The stage factors the automatic rule asks for, given the recorded outcomes (docs/design_format.md), and the
    reason it ends with: the first stage at factor 1; when it is capped while progressing (relative residual at most
    `progress`) its extension, the same (factor, from) marked "extension"; after a cap the continuation, in which the
    step becomes the step tried (f - accepted) once the trial is clipped at 1. Factors are dyadic: they are compared
    exactly. The extension marks are part of the rule: a record whose marks differ ends with "extension marks"."""
    want = [(1.0, 0.0)]
    first, rest = steps[0], steps[1:]
    if first["reason"] == "iteration_cap" and first["relative_residual"] <= progress:
        want.append((1.0, 0.0))
        if not rest:
            return want, None
        first, rest = rest[0], rest[1:]
        if not first.get("extension"):
            return want, "extension marks"
    if any(st.get("extension") for st in rest) or ("extension" in steps[0]):
        return want, "extension marks"
    if first["reason"] != "iteration_cap":
        return want, first["reason"]
    acc, d = 0.0, first_step
    for st in rest:
        f = min(1.0, acc + d)
        d = f - acc
        want.append((f, acc))
        if st["reason"] == "converged":
            acc = f
            if acc == 1.0:
                return want, "converged"
            d *= 2.0
        elif st["reason"] == "iteration_cap":
            d *= 0.5
            if d < min_step:
                return want, "continuation_step_underflow"
        else:
            return want, st["reason"]
    return want, None   # the record ended before the rule did


# ------------------------------------------------------------------------------------------------- the CLI
def axmp_exe() -> str:
    from axionmultiphysics._paths import axmp_path
    exe = axmp_path()
    assert exe, "the axmp executable is needed (AXMP_EXE or a build)"
    return str(exe)


def run_cli(args: list, env: dict | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess:
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run([axmp_exe()] + [str(a) for a in args], capture_output=True, text=True, env=e,
                          cwd=str(cwd) if cwd else None, timeout=3600)


def write_doc(doc: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))
    return path


def validate(doc: dict, tmp_path: Path, name: str = "doc") -> tuple[int, dict]:
    """`axmp validate` on `doc`: (exit status, the printed JSON)."""
    p = run_cli(["validate", write_doc(doc, tmp_path / f"{name}.json")])
    return p.returncode, json.loads(p.stdout)


# ------------------------------------------------------------------------------- the non-convergence marks
DERIVED_BLOCKS = ("coupling", "fields", "forces", "pickup", "fullwave")


def assert_marked_not_converged(data: dict, reason: str, status: str = "not_converged"):
    """Results written; the top level, every derived block present and every benchmark entry carry the status (a
    block with a status of its own, such as the 3D full wave's, keeps it and carries the mark as static_status); the
    first warning names the reason; static.nonlinear says why."""
    assert data.get("status") == status, data.get("status")
    for key in DERIVED_BLOCKS:
        blk = data.get(key)
        if isinstance(blk, dict) and blk:
            if "static_status" in blk:
                assert blk["static_status"] == status and blk.get("status") not in (None, status), (key, blk.get("status"))
            else:
                assert blk.get("status") == status, (key, blk.get("status"))
    for b in data.get("benchmarks", []):
        assert b.get("status") == status or b.get("static_status") == status, b
    assert data["warnings"] and data["warnings"][0].startswith(NOT_CONVERGED_PREFIX.format(reason=reason)), \
        data["warnings"][:2]


def assert_not_marked(data: dict):
    """A converged solve: no status key anywhere it would be added (existing designs keep their bytes; a block's own
    status, such as the 3D full wave's, is not a mark)."""
    assert "status" not in data, data.get("status")
    for key in DERIVED_BLOCKS:
        if isinstance(data.get(key), dict):
            assert data[key].get("status") not in ("not_converged", "law_out_of_range"), key
            assert "static_status" not in data[key], key
    for b in data.get("benchmarks", []):
        assert "status" not in b and "static_status" not in b, b
    assert not any(w.startswith("nonlinear static solve not converged") for w in data.get("warnings", []))
    assert not any(w.startswith(HOOK_NOTE) for w in data.get("warnings", [])), data["warnings"]


def assert_hook_noted(data: dict, value: str):
    """A solve under the test hook says so in its warnings, with the value."""
    assert any(w.startswith(f"{HOOK_NOTE}'{value}' is active") for w in data.get("warnings", [])), data["warnings"]
