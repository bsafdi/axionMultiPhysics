"""Cost of the 3D nonlinear static solve, and the options of its linear solves (preconditioner, inexact Newton, lagging).

The study of docs/validation/ams_robustness.md, section "Nonlinear static solves": the same designs solved with each
option of `solver.static.linear` (AMS on the true tangent or on the isotropic secant operator, PCG or FGMRES around
either, a fixed or an Eisenstat-Walker tolerance, the AMS hierarchy rebuilt at every Newton step or lagged), with the
cost of each solve counted in linear solves of the same design. The designs are generic: a spherical shell of a soft
material (thickness / radius 0.1) in a uniform field, below, at and far beyond its knee, with a sharp knee law and
with a smooth law (a tabulated Frohlich-Kennelly curve) over initial permeabilities 1e2 .. 5e4; a winding-driven core
without a background; a superconducting ring with a prescribed net current next to saturating iron (lift solves).

    python benchmarks/newton_cost_3d.py plan [--pre]              # the cells and their estimated cost
    python benchmarks/newton_cost_3d.py write DIR [CELL ...]       # the design (and environment) of each cell
    python benchmarks/newton_cost_3d.py run DIR [--pre] [--only REGEX] [--budget-min M] [--timeout-min T] [--cores N]
    python benchmarks/newton_cost_3d.py cell DIR CELL              # one cell (what `run` starts)
    python benchmarks/newton_cost_3d.py collect DIR [--doc]        # record + markdown (--doc: into the page)

A cell is CASE/CONFIG/npRANKS. `run` starts the pending cells (those without DIR/<cell>/summary.json) side by side on
the node's cores, each in its own process with a time limit, and stops launching when the next one could not finish
within the budget: a chain of short jobs completes the plan. `--pre` selects the cells that run on a build without the
options (the reference configuration, and FGMRES through AXMP_SOLVER_FGMRES for every solve); they are the sizing and
the "before" column of the study.

The cost of a solve in linear solves is the static phase's time (timing.static_s: the initial guess, every Newton
stage with its assemblies, solves and line search, the gauge-bias estimate) over the time of the initial guess's
solves. Every cell starts from `initial_guess: "linear"`, the solve of the same design with the law at its initial
permeability, so that guess is the linear solve of the design. Every design is also solved with the law replaced by
that linear material (`linear_twin`), the direct measurement of the same quantity.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import nonlinear_magnetic_reference as nmr  # noqa: E402

REC = ROOT / "benchmarks" / "records" / "newton_cost_3d.json"
DOC = ROOT / "docs" / "validation" / "ams_robustness.md"
BEGIN, END = "<!-- newton_cost_3d:begin -->", "<!-- newton_cost_3d:end -->"
FORMAT = "axionmultiphysics.newton_cost_3d/1"
MU0 = nmr.MU0

# ---------------------------------------------------------------------------------------------- materials
H_OVER_HK = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 35.0, 60.0, 100.0,
             200.0, 500.0, 1e3, 3e3, 1e4, 4.2e4]


def knee(mu_r: float, B_sat: float) -> dict:
    return {"kind": "iron", "bh": "knee", "mu_r": float(mu_r), "B_sat": float(B_sat)}


def frohlich(mu_r0: float, J_s: float) -> dict:
    """B(H) = mu0 H + J_s H / (H_k + H), H_k = J_s / (mu0 (mu_r0 - 1)) (Frohlich 1881, Kennelly 1891): initial slope
    mu0 mu_r0, smooth, tabulated (the table law interpolates with monotone cubics and continues with slope 1/mu0)."""
    hk = J_s / (MU0 * (mu_r0 - 1.0))
    H = [hk * x for x in H_OVER_HK]
    return {"kind": "iron", "bh": "table", "B": [MU0 * h + J_s * h / (hk + h) for h in H], "H": H}


# --------------------------------------------------------------------------------------------------- cases
SHELL_B, SHELL_A = 0.15, 0.135           # outer and inner radius, m (thickness / radius 0.1)
SHELL_MESH = {"size": 0.12, "surface_size": 0.015, "order": 2}
# The sharp knee at mu_r 5e4 at the knee and beyond: today's solve takes more than 20 min on 8 ranks on SHELL_MESH (27
# Newton steps of 223-622 PCG iterations, not converged); on this mesh (62k DOFs) it converges in 33 steps and 2 min
# with the same pathology (PCG 125-603 per step against 88 for the linear solve), so the full matrix runs here, and
# SHELL_MESH keeps a capped case of the same design (the first 10 Newton steps) for the per-step counts at size.
SHELL_MESH_COARSE = {"size": 0.12, "surface_size": 0.015, "order": 1}
CAPPED = {"max_iterations": 10, "continuation": {"scale": "sources", "factors": [1.0]}}
CORE_MESH = {"size": 0.1, "surface_size": 0.02, "order": 2}   # surface 0.01: 1.08 M DOFs, 6 min a cell (sized)
RING_MESH = {"size": 0.12, "surface_size": 0.015, "order": 2}
# the linear shell's largest wall field over the saturation. "knee" is 1.5, not 1: at 1 the solution's wall field
# stays just below B_sat (1.47 T measured at order 1), so a knee law is still linear there and Newton has nothing to do
REGIMES = {"below": 0.3, "knee": 1.5, "deep": 5.0}


def shell_wall_factor(mu_r: float) -> float:
    """Largest |B| in the wall of the linear shell over B0, at the equator (Jackson 5.12; the potential of
    nonlinear_magnetic_reference.linear_shell_multipole with l = 1)."""
    m = nmr.linear_shell_multipole(mu_r, SHELL_A, SHELL_B, 1)
    return max(mu_r * abs(m["shell_C"] + m["shell_D"] / r ** 3)
               for r in [SHELL_A + (SHELL_B - SHELL_A) * k / 50 for k in range(51)])


def _sig(x: float) -> float:
    return float(f"{x:.3g}")


def shell(law: str, mu_r: float, regime: str, mesh: dict | None = None) -> dict:
    J = 1.5
    mat = knee(mu_r, J) if law == "knee" else frohlich(mu_r, J)
    B0 = _sig(REGIMES[regime] * J / shell_wall_factor(mu_r))
    return {"schema": "axionmultiphysics.design/1", "name": f"shell_{law}", "symmetry": "3d",
            "description": "a spherical shell of a soft material (thickness / radius 0.1) in a uniform field",
            "materials": {"fe": mat},
            "regions": [{"name": "shell", "solid": {"difference": [
                {"sphere": {"center": [0.0, 0.0, 0.0], "radius": SHELL_B}},
                {"sphere": {"center": [0.0, 0.0, 0.0], "radius": SHELL_A}}]}, "material": "fe"}],
            "background": {"type": "uniform", "Bz": B0},
            "mesh": dict(mesh or SHELL_MESH)}


def core(law: str, NI: float) -> dict:
    mat = knee(1e3, 2.0) if law == "knee" else frohlich(1e3, 2.0)
    rev = lambda r, z: {"revolve": {"profile": {"rect": {"r": r, "z": z}}}}  # noqa: E731
    return {"schema": "axionmultiphysics.design/1", "name": f"core_{law}", "symmetry": "3d",
            "description": "a soft-iron core in a solenoid winding (no background)",
            "materials": {"fe": mat},
            "regions": [{"name": "core", "solid": rev([0.0, 0.06], [-0.1, 0.1]), "material": "fe"},
                        {"name": "coil", "solid": rev([0.16, 0.18], [-0.2, 0.2]), "material": "winding"}],
            "windings": [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": float(NI)}],
            "mesh": dict(CORE_MESH)}


def ring_iron(mesh: dict | None = None, net_current: float = 1e4) -> dict:
    """A superconducting ring with a prescribed net current (a free master: lift solves in every Newton step) above a
    saturating knee-law sphere, in a uniform field."""
    return {"schema": "axionmultiphysics.design/1", "name": "ring_iron", "symmetry": "3d",
            "description": "a superconducting ring with a prescribed net current next to saturating iron",
            "materials": {"fe": knee(1e3, 2.0)},
            "regions": [{"name": "ball", "solid": {"sphere": {"center": [0.0, 0.0, 0.0], "radius": 0.08}},
                         "material": "fe"},
                        {"name": "ring", "solid": {"revolve": {"profile": {"rect": {"r": [0.12, 0.15],
                                                                                    "z": [0.10, 0.13]}}}},
                         "material": "nb"}],
            "superconductors": [{"body": "ring", "azimuthal": {"net_current": float(net_current)}}],
            "background": {"type": "uniform", "Bz": 1.0},
            "mesh": dict(mesh or RING_MESH)}


_W = SHELL_A + 0.5 * (SHELL_B - SHELL_A)
POINTS = {
    "shell": {"cavity_centre": (0.0, 0.0, 0.0), "cavity_off": (0.05, 0.02, 0.03), "wall_equator": (_W, 0.0, 0.0),
              "wall_pole": (0.0, 0.0, _W), "wall_45": (_W / 2 ** 0.5, 0.0, _W / 2 ** 0.5),
              "outside_equator": (0.3, 0.0, 0.0), "outside_pole": (0.0, 0.0, 0.3)},
    "core": {"centre": (0.0, 0.0, 0.0), "core_off": (0.03, 0.0, 0.05), "core_end": (0.0, 0.0, 0.09),
             "gap": (0.1, 0.0, 0.0), "outside_axis": (0.0, 0.0, 0.3), "outside_side": (0.3, 0.0, 0.0)},
    "ring": {"centre": (0.0, 0.0, 0.0), "ball": (0.05, 0.0, 0.0), "above": (0.0, 0.0, 0.2),
             "beside_ring": (0.135, 0.0, 0.0), "outside": (0.3, 0.0, 0.0)},
}


def cases() -> dict:
    """case id -> (design, points kind). A design may carry solver.static keys of its own (the capped case)."""
    out = {"shell_knee_50000_below": (shell("knee", 5e4, "below"), "shell")}
    for regime in ("knee", "deep"):
        out[f"shell_knee_50000_{regime}_o1"] = (shell("knee", 5e4, regime, SHELL_MESH_COARSE), "shell")
    capped = shell("knee", 5e4, "knee")
    capped["solver"] = {"static": copy.deepcopy(CAPPED)}
    out["shell_knee_50000_knee_capped"] = (capped, "shell")
    for regime in REGIMES:
        out[f"shell_smooth_50000_{regime}"] = (shell("smooth", 5e4, regime), "shell")
    for mu in (1e2, 1e3, 1e4):
        out[f"shell_smooth_{mu:g}_knee"] = (shell("smooth", mu, "knee"), "shell")
    out["shell_knee_1000_knee"] = (shell("knee", 1e3, "knee"), "shell")
    # the core's field is about mu0 NI / (0.4 m) / N with a demagnetizing factor N of about 0.2: B_sat (2 T) near
    # 1.3e5 ampere-turns; 6.27e5 saturates the whole core (measured: 3.3 T, saturated fraction 1)
    out["core_knee_knee"] = (core("knee", 1.7e5), "core")
    out["core_knee_deep"] = (core("knee", 6.27e5), "core")
    out["core_smooth_knee"] = (core("smooth", 1.7e5), "core")
    out["ring_iron"] = (ring_iron(), "ring")
    return out


def sizing_cases() -> dict:
    """Mesh candidates of the shell at its knee, and the sharp knee at mu_r 5e4 on a coarse mesh (the sizing only)."""
    out = {f"size_o{o}_s{s * 1e3:g}mm": (shell("knee", 5e4, "knee", {"size": 0.12, "surface_size": s, "order": o}),
                                        "shell")
           for o, s in ((1, 0.0075), (2, 0.0075))}  # (2, 0.015) is SHELL_MESH: the case shell_knee_50000_knee
    for regime in ("knee", "deep"):
        out[f"size_sharp_o1_{regime}"] = (shell("knee", 5e4, regime, SHELL_MESH_COARSE), "shell")
    return out


# ------------------------------------------------------------------------------------------------- configs
# `linear`: the value of solver.static.linear (None: the key is absent: today's solve, the reference of every cell).
# Every configuration names its tolerance: without the key the engine chooses by the design (the cells measured
# before inexact steps became a default ran without it, bit-identical to "fixed": the written-out defaults' test).
CONFIGS = {
    "base": {"linear": {"tolerance": "fixed"}},
    "tangent_pcg": {"linear": {"preconditioner": "tangent", "krylov": "pcg", "tolerance": "fixed", "lagging": 0}},
    "secant_pcg": {"linear": {"tolerance": "fixed", "preconditioner": "secant"}},
    "tangent_fgmres": {"linear": {"tolerance": "fixed", "krylov": "fgmres"}},
    "secant_fgmres": {"linear": {"tolerance": "fixed", "preconditioner": "secant", "krylov": "fgmres"}},
    "ew": {"linear": {"tolerance": "eisenstat_walker"}},
    "lag3": {"linear": {"tolerance": "fixed", "lagging": 3}},
    "ew_lag3": {"linear": {"tolerance": "eisenstat_walker", "lagging": 3}},
    "ew_lag1.5": {"linear": {"tolerance": "eisenstat_walker", "lagging": 1.5}},
    "ew_lag6": {"linear": {"tolerance": "eisenstat_walker", "lagging": 6}},
    "linear_twin": {"linear": None, "twin": True},
    # the reference of the accuracy comparison: exact steps converged to a relative residual of 1e-13
    "tight": {"linear": {"tolerance": "fixed"}, "static": {"newton_rtol": 1e-13, "max_iterations": 60}},
    # before the options exist: FGMRES for every solve of the design (the environment knob of SolverOpts)
    "pre_fgmres": {"linear": None, "env": {"AXMP_SOLVER_FGMRES": "1"}},
}
MAIN = ["base", "secant_pcg", "tangent_fgmres", "secant_fgmres", "ew", "lag3", "ew_lag3", "linear_twin"]
RANKS_MAIN = 8
RANKS_OTHER = (4, 16)   # with 8: a factor 4 in each direction, in jobs of 20 cores (lr7 backfills those)


def plan(pre: bool = False) -> list[str]:
    cs = cases()
    if pre:  # the sizing and the "before" column: the reference on every case, FGMRES and the twin on a subset
        out = [f"{c}/base/np{RANKS_MAIN}" for c in sizing_cases()]
        out += [f"{c}/base/np{RANKS_MAIN}" for c in cs]
        for c in ("shell_knee_50000_knee_o1", "shell_smooth_50000_knee", "core_knee_knee", "ring_iron"):
            out += [f"{c}/{k}/np{RANKS_MAIN}" for k in ("pre_fgmres", "linear_twin")]
        out += [f"shell_knee_50000_knee_o1/base/np{n}" for n in RANKS_OTHER]
        return out
    out = [f"{c}/{k}/np{RANKS_MAIN}" for c in cs for k in MAIN if not (c.endswith("_capped") and k == "linear_twin")]
    out.append(f"shell_smooth_50000_knee/tangent_pcg/np{RANKS_MAIN}")  # written-out defaults = base, at study size
    for c in ("shell_knee_50000_knee_o1", "shell_smooth_50000_knee"):
        for k in ("base", "ew_lag3", "secant_pcg"):
            out += [f"{c}/{k}/np{n}" for n in RANKS_OTHER]
        out += [f"{c}/{k}/np{RANKS_MAIN}" for k in ("ew_lag1.5", "ew_lag6")]
    out += [f"{c}/tight/np{RANKS_MAIN}" for c in cs if not c.endswith("_capped")]
    return out


def split(cell: str) -> tuple[str, str, int]:
    c, k, n = cell.split("/")
    return c, k, int(n[2:])


def design_of(cell: str) -> tuple[dict, dict, str]:
    """(design, environment, points kind) of a cell."""
    c, k, _ = split(cell)
    allc = {**cases(), **sizing_cases()}
    doc, kind = copy.deepcopy(allc[c][0]), allc[c][1]
    cfg = CONFIGS[k]
    if cfg.get("twin"):
        for m in doc["materials"].values():
            mu = m["mu_r"] if m.get("bh") == "knee" else None
            if mu is None:  # the table's initial slope
                mu = (m["B"][1] - m["B"][0]) / (m["H"][1] - m["H"][0]) / MU0
            m.clear()
            m.update({"kind": "linear", "mu_r": float(mu)})
    static = {"initial_guess": "linear", "gauge_refresh": 0, **doc.pop("solver", {}).get("static", {})}
    static.update(copy.deepcopy(cfg.get("static", {})))
    if cfg.get("linear") is not None:
        static["linear"] = copy.deepcopy(cfg["linear"])
    if not cfg.get("twin"):
        doc["solver"] = {"static": static}
    return doc, dict(cfg.get("env", {})), kind


# --------------------------------------------------------------------------------------------------- a cell
def summarize(res, cell: str, kind: str, wall_s: float, n_free: int) -> dict:
    """The cell's record. `n_free`: the free masters (generators with a prescribed net current), one lift solve each
    after every Newton step's solve and after the guess's."""
    d = res.data
    st = d.get("static", {})
    nl = st.get("nonlinear", {}) or {}
    solves = d["solver"]["solves"]
    n_guess = 1 + n_free  # the guess's solves: the first of the static phase, plus one lift solve per free master
    sec = lambda s: s.get("setup_s", 0) + s.get("clean_s", 0) + s.get("solve_s", 0)  # noqa: E731
    guess_s = sum(sec(s) for s in solves[:n_guess])
    hist = nl.get("history", []) or []
    step_solves = solves[n_guess:n_guess + (1 + n_free) * nl.get("total_newton_iterations", len(hist))]
    keys = ("iter", "relative_residual", "step", "halvings", "accepted_by", "slope_J", "merit_J", "merit_after_J",
            "forcing_term", "linear_tolerance", "krylov_iterations", "linear_relative_residual", "preconditioner",
            "descent_retries", "residual_retries", "lagging_count", "lift_solves")
    pts = POINTS[kind]
    s = res.sample([p[0] for p in pts.values()], [p[1] for p in pts.values()], [p[2] for p in pts.values()])
    samples = {k: [float(s["Bx"][i]), float(s["By"][i]), float(s["Bz"][i])] for i, k in enumerate(pts)}
    timing = d.get("timing", {})
    out = {
        "cell": cell, "dofs": d["mesh"]["dofs"], "elements": d["mesh"]["elements"], "order": d["mesh"]["order"],
        "ranks": d["mesh"]["mpi_ranks"], "status": d.get("status", "converged"),
        "converged": nl.get("converged", True), "reason": nl.get("reason"),
        "newton_iterations": nl.get("newton_iterations"), "total_newton_iterations": nl.get("total_newton_iterations"),
        "relative_residual": nl.get("relative_residual"), "initial_guess": nl.get("initial_guess"),
        "stages": len(nl["continuation"]["steps"]) if "continuation" in nl else (1 if nl else 0),
        "history": [{k: e[k] for k in keys if k in e} for e in hist],
        "krylov_guess": sum(x["iterations"] for x in solves[:n_guess]),
        "krylov_steps": [x["iterations"] for x in step_solves[::1 + n_free]],
        "krylov_total": d["solver"]["pcg_iterations_total"], "solves": len(solves),
        "setup_seconds_total": sum(x.get("setup_s", 0) for x in solves),
        "krylov_seconds_total": sum(x.get("solve_s", 0) for x in solves),
        "guess_seconds": guess_s, "static_seconds": timing.get("static_s"), "total_seconds": timing.get("total_s"),
        "cost_in_linear_solves": (timing["static_s"] / guess_s) if guess_s > 0 and "static_s" in timing else None,
        "max_linear_relative_residual": d["solver"].get("max_relative_residual"),
        "linear": nl.get("linear"), "regions": nl.get("regions"),
        "merit_J": hist[-1].get("merit_after_J") if hist else None,
        "samples": samples, "warnings": d.get("warnings", [])[:6], "wall_seconds": wall_s,
        "last_step_field_change": nl.get("last_step_field_change"),
        "revision": os.environ.get("NEWTON_COST_REVISION"),
        "machine": os.environ.get("NEWTON_COST_MACHINE"),
    }
    return out


def run_cell(root: Path, cell: str) -> dict:
    import axionmultiphysics as axmp
    doc, env, kind = design_of(cell)
    _, _, ranks = split(cell)
    os.environ.update(env)
    # a solve that runs out of time is stopped by Design.solve, which then keeps the solver's log (mpi_solve.log)
    limit = float(os.environ.get("NEWTON_COST_CELL_TIMEOUT", "0"))
    if limit > 0:
        os.environ["AXMP_MPI_TIMEOUT"] = str(max(60.0, limit - 45.0))
    work = root / cell.replace("/", "__")
    work.mkdir(parents=True, exist_ok=True)
    (work / "design.json").write_text(json.dumps(doc, indent=1))
    t0 = time.time()
    try:
        res = axmp.Design(doc).solve(work / "run", verbose=2, mpi_ranks=ranks, self_force=False)
        n_free = sum(1 for x in doc.get("superconductors", []) if "net_current" in x.get("azimuthal", {}))
        out = summarize(res, cell, kind, time.time() - t0, n_free)
    except Exception as e:  # recorded: a refusal (before the options exist) or a failure is a result of the cell
        msg = f"{type(e).__name__}: {e}"
        for prefix in {str(work), str(work.resolve())}:  # keep the record free of the machine's directories
            msg = msg.replace(prefix + "/", "")
        out = {"cell": cell, "error": "timeout" if "exceeded AXMP_MPI_TIMEOUT" in msg else msg[:2000],
               "detail": msg[:2000], "wall_seconds": time.time() - t0}
        log = work / "run" / "mpi_solve.log"
        if log.exists():  # where the solve was when it stopped
            text = log.read_text(errors="replace")
            lines = [x for x in text.splitlines() if "newton" in x or "Newton" in x
                     or "AMS-PCG" in x or "continuation" in x or "stage" in x]
            out["log_tail"] = lines[-60:]
    (work / "summary.json").write_text(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------------------------------------- runner
def run(root: Path, cells: list[str], cores: int, budget_s: float, timeout_s: float) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("NEWTON_COST_REVISION"):   # the code's revision (set it when running from an export)
        rev = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"], capture_output=True, text=True)
        os.environ["NEWTON_COST_REVISION"] = rev.stdout.strip() or "unknown"
    pending = [c for c in cells if not (root / c.replace("/", "__") / "summary.json").exists()]
    t0 = time.time()
    running: dict = {}
    free = cores
    print(f"{len(pending)} pending of {len(cells)}; {cores} cores; budget {budget_s:.0f} s", flush=True)
    while pending or running:
        launched = False
        for c in list(pending):
            n = split(c)[2]
            if n <= free and time.time() - t0 + timeout_s <= budget_s:
                log = open(root / (c.replace("/", "__") + ".log"), "w")
                p = subprocess.Popen([sys.executable, __file__, "cell", str(root), c], stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True,
                                     env={**os.environ, "NEWTON_COST_CELL_TIMEOUT": str(timeout_s)})
                running[c] = (p, time.time(), n, log)
                free -= n
                pending.remove(c)
                launched = True
                print(f"{time.time() - t0:7.0f} s start {c}", flush=True)
        for c, (p, ts, n, log) in list(running.items()):
            if p.poll() is not None or time.time() - ts > timeout_s:
                if p.poll() is None:
                    os.killpg(p.pid, 9)
                    p.wait()
                    w = root / c.replace("/", "__")
                    w.mkdir(parents=True, exist_ok=True)
                    (w / "summary.json").write_text(json.dumps({"cell": c, "error": "timeout",
                                                                "wall_seconds": time.time() - ts}))
                log.close()
                free += n
                del running[c]
                print(f"{time.time() - t0:7.0f} s end   {c} ({time.time() - ts:.0f} s, exit {p.returncode})",
                      flush=True)
        if not launched and pending and not running and not any(
                split(c)[2] <= free and time.time() - t0 + timeout_s <= budget_s for c in pending):
            break  # nothing fits in the remaining budget
        time.sleep(2)
    print(f"left pending: {len(pending)}", flush=True)


# -------------------------------------------------------------------------------------------------- collect
def _diff(a: dict, b: dict) -> float:
    scale = max(math.sqrt(sum(x * x for x in v)) for v in b.values())
    worst = max(math.sqrt(sum((x - y) ** 2 for x, y in zip(a[k], b[k]))) for k in b)
    return worst / max(scale, 1e-300)


def tight_reference(t: dict | None) -> bool:
    """A `tight` cell serves as the reference when it converged to 1e-13, or stopped at the merit's round-off floor
    below 1e-12 (the ring: the line search collapses at 2e-13, where no trial can show a decrease)."""
    return bool(t) and "samples" in t and (bool(t.get("converged")) or (
        t.get("reason") == "line_search_collapsed" and (t.get("relative_residual") or 1.0) < 1e-12))


def _diff_local(a: dict, b: dict) -> float:
    """The largest difference over the points, each relative to that point's field in `b`."""
    return max(math.sqrt(sum((x - y) ** 2 for x, y in zip(a[k], b[k]))) /
               max(math.sqrt(sum(x * x for x in b[k])), 1e-300) for k in b)


# The code revision of the cells measured before the record carried one: the commit whose code the worktree's build
# held when the cell ran (inferred from the run's time and the commit sequence).
_REVISION_BEFORE = {"ew": "pre-0.3.0 study revision B",
                    "lag3": "pre-0.3.0 study revision C", "ew_lag3": "pre-0.3.0 study revision C",
                    "ew_lag1.5": "pre-0.3.0 study revision C", "ew_lag6": "pre-0.3.0 study revision C"}


def collect(root: Path) -> dict:
    cells = {}
    for p in sorted(root.glob("*/summary.json")):
        s = json.loads(p.read_text())
        if not s.get("revision"):
            s["revision"] = _REVISION_BEFORE.get(split(s["cell"])[1], "pre-0.3.0 study revision A") + " (inferred)"
        cells[s["cell"]] = s
    for c, s in cells.items():
        case, k, n = split(c)
        # per-step counts: the history's (the last stage's steps, each with its retries and repeat), where it has them
        hist = s.get("history") or []
        if hist and all("krylov_iterations" in e for e in hist):
            s["krylov_steps"] = [e["krylov_iterations"] for e in hist]
        ref = cells.get(f"{case}/base/np{n}")
        if ref and "samples" in s and "samples" in ref and k not in ("base", "linear_twin", "tight"):
            s["field_difference_vs_base"] = _diff(s["samples"], ref["samples"])
        tight = cells.get(f"{case}/tight/np{RANKS_MAIN}")
        if tight_reference(tight) and "samples" in s and k not in ("linear_twin", "tight"):
            s["field_difference_vs_tight"] = _diff(s["samples"], tight["samples"])
            s["field_difference_vs_tight_local"] = _diff_local(s["samples"], tight["samples"])
        twin = cells.get(f"{case}/linear_twin/np{n}")
        # a time ratio only between cells of one machine (the cells measured before carried none: lr7)
        same_machine = (twin or {}).get("machine") or "lr7"
        if (twin and twin.get("static_seconds") and s.get("static_seconds")
                and (s.get("machine") or "lr7") == same_machine):
            s["cost_in_linear_twin_solves"] = s["static_seconds"] / twin["static_seconds"]
    return {"format": FORMAT, "cells": cells}


def _machines(cells: dict) -> str:
    m = {}
    for c, s in cells.items():
        m.setdefault(s.get("machine") or "lr7", []).append(c)
    return "; ".join(f"{k} ({len(v)} cells)" for k, v in sorted(m.items()))


def _f(x, fmt="{:.3g}"):
    return "-" if x is None else fmt.format(x)


def _per_step(s: dict) -> str:
    k = s.get("krylov_steps") or []
    return f"{sum(k) / len(k):.0f} / {max(k)}" if k else "-"


def _cell(s: dict | None, what: str) -> str:
    if s is None:
        return "not run"
    if "error" in s:
        return "timeout" if s["error"] == "timeout" else "error"
    if not s.get("converged", True):
        return f"not converged ({s.get('reason')})"
    cost = f"{_f(s.get('cost_in_linear_twin_solves'))} ({_f(s.get('cost_in_linear_solves'))})"
    if what == "ranks":
        return f"{_per_step(s)} / {_f(s.get('cost_in_linear_solves'))}"
    if what == "pc":
        return f"{s['total_newton_iterations']} / {_per_step(s)} / {cost}"
    lin = s.get("linear") or {}
    return (f"{s['total_newton_iterations']} / {lin.get('ams_setups', s['total_newton_iterations'])} / "
            f"{s['krylov_total']} / {cost}")


def markdown(rec: dict) -> str:
    cells = rec["cells"]
    names = list(cases())
    n = RANKS_MAIN
    out = [BEGIN, "",
           f"Generated by `benchmarks/newton_cost_3d.py collect` from `benchmarks/records/newton_cost_3d.json` "
           f"({len(cells)} cells). Cost: the static phase's time (`timing.static_s`) over that of the linear twin "
           f"(the design with the law replaced by its initial permeability), and in parentheses over the initial "
           f"guess's solves (the same linear problem inside the run); {n} MPI ranks unless stated. Machines: "
           f"{_machines(cells)}; a time ratio is taken only between cells of one machine (else '-').", "",
           "**Preconditioner options** (fixed tolerance, hierarchy rebuilt every step): Newton iterations / Krylov "
           "iterations per step (mean / max) / cost in linear solves.", "",
           "| case | AMS(tangent) PCG | AMS(secant) PCG | AMS(tangent) FGMRES | AMS(secant) FGMRES |",
           "|---|---|---|---|---|"]
    for c in names:
        row = [_cell(cells.get(f"{c}/{k}/np{n}"), "pc") for k in ("base", "secant_pcg", "tangent_fgmres",
                                                                 "secant_fgmres")]
        out.append(f"| {c} | " + " | ".join(row) + " |")
    out += ["", "**Inexact Newton and lagging** (AMS on the tangent, PCG): Newton iterations / AMS setups / Krylov "
                "iterations (all solves) / cost in linear solves; the linear twin's static time.", "",
            "| case | reference | Eisenstat-Walker | lagging 3 | both | linear twin (s) |",
            "|---|---|---|---|---|---|"]
    for c in names:
        row = [_cell(cells.get(f"{c}/{k}/np{n}"), "cost") for k in ("base", "ew", "lag3", "ew_lag3")]
        twin = cells.get(f"{c}/linear_twin/np{n}", {})
        out.append(f"| {c} | " + " | ".join(row) + f" | {_f(twin.get('static_seconds'))} |")
    acc = ("base", "ew", "lag3", "ew_lag3", "tangent_fgmres", "secant_pcg")
    out += ["", "**Distance to a tightly converged solution** (exact steps to a relative residual of 1e-13, "
                "`tight`): the largest field difference over the sample points relative to the largest field there, "
                "and in parentheses relative to the field at that point; converged cells only.", "",
            "| case | tight's residual (last step) | " + " | ".join(acc) + " |", "|---|---|" + "---|" * len(acc)]
    for c in names:
        t = cells.get(f"{c}/tight/np{n}")
        if not tight_reference(t):
            continue
        row = []
        for k in acc:
            s = cells.get(f"{c}/{k}/np{n}") or {}
            row.append("-" if not s.get("converged") or "field_difference_vs_tight" not in s else
                       f"{_f(s['field_difference_vs_tight'], '{:.2g}')} "
                       f"({_f(s['field_difference_vs_tight_local'], '{:.2g}')})")
        out.append(f"| {c} | {_f(t.get('relative_residual'), '{:.1e}')} "
                   f"({_f(t.get('last_step_field_change'), '{:.1e}')}) | " + " | ".join(row) + " |")
    ranked = sorted({split(c)[2] for c in cells})
    out += ["", "**Ranks**: Krylov iterations per step (mean / max) and cost in linear solves.", "",
            "| case | configuration | " + " | ".join(f"{r} ranks" for r in ranked) + " |",
            "|---|---|" + "---|" * len(ranked)]
    for c in ("shell_knee_50000_knee_o1", "shell_smooth_50000_knee"):
        for k in ("base", "ew_lag3", "secant_pcg"):
            row = []
            for r in ranked:
                s = cells.get(f"{c}/{k}/np{r}")
                row.append("-" if s is None else _cell(s, "ranks"))
            out.append(f"| {c} | {k} | " + " | ".join(row) + " |")
    revs = {}
    for c, s in cells.items():
        revs.setdefault(str(s.get("revision")), []).append(split(c)[1])
    out += ["", "Code revisions of the cells: " + "; ".join(
        f"{r}: {', '.join(sorted(set(ks)))}" for r, ks in sorted(revs.items())) + ".", "", END]
    return "\n".join(out)


def doc_section(text: str) -> str | None:
    if BEGIN not in text or END not in text:
        return None
    return text[text.index(BEGIN):text.index(END) + len(END)]


# --------------------------------------------------------------------------------------------------- main
def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--pre", action="store_true")
    p = sub.add_parser("write")
    p.add_argument("dir")
    p.add_argument("cells", nargs="*")
    p = sub.add_parser("run")
    p.add_argument("dir")
    p.add_argument("--pre", action="store_true")
    p.add_argument("--only", default="")
    p.add_argument("--budget-min", type=float, default=23.0)
    p.add_argument("--timeout-min", type=float, default=12.0)
    p.add_argument("--cores", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 1)))
    p = sub.add_parser("cell")
    p.add_argument("dir")
    p.add_argument("cell")
    p = sub.add_parser("collect")
    p.add_argument("dir")
    p.add_argument("--doc", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        for c in plan(a.pre):
            print(c)
        return 0
    if a.cmd == "write":
        for c in a.cells or plan():
            doc, env, _ = design_of(c)
            w = Path(a.dir) / c.replace("/", "__")
            w.mkdir(parents=True, exist_ok=True)
            (w / "design.json").write_text(json.dumps(doc, indent=1))
            (w / "env.json").write_text(json.dumps(env))
        return 0
    if a.cmd == "run":
        cells = [c for c in plan(a.pre) if re.search(a.only, c)]
        run(Path(a.dir), cells, a.cores, a.budget_min * 60, a.timeout_min * 60)
        return 0
    if a.cmd == "cell":
        out = run_cell(Path(a.dir), a.cell)
        return 0 if "error" not in out else 1
    if a.cmd == "collect":
        rec = collect(Path(a.dir))
        REC.parent.mkdir(parents=True, exist_ok=True)
        REC.write_text(json.dumps(rec, indent=1) + "\n")
        md = markdown(rec)
        print(md)
        if a.doc:
            text = DOC.read_text()
            old = doc_section(text)
            DOC.write_text(text.replace(old, md) if old else text.rstrip("\n") + "\n\n" + md + "\n")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
