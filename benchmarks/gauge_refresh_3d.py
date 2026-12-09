"""The proximal gauge refresh of the 3D static solve with a background and iron, against a converged reference.

The gauge mass biases the field of a shielded volume (benchmarks/gauge_bias_3d.py measures the bias and the engine's
one-solve estimate). The refresh removes it: after the drive's last Newton stage converged at u_k, a stage whose
functional has eps/2 |u - u_k|^2 in place of eps/2 |u|^2, warm-started at u_k (iterated Tikhonov regularization:
the stage's source is M_eps times the previous bias instead of M_eps u, so one stage multiplies the bias by about the
bias's own relative size). By default the engine runs it when its estimate exceeds the threshold 1e-6.

The reference must be converged further than the bias: a gauge-free solve at the default tolerances is itself wrong by
about 4e-12 times the shielding factor S in a shielded cavity (1.4e-5 behind S = 6e6), so here the reference is the
tight gauged solve with the refresh forced (solver.static.gauge_refresh 2: stages until the estimate of the bias left
is at most 1e-6, one in practice; AXMP_SOLVER_TOL = 1e-14, solver.static.newton_rtol 1e-12; the gauge-free singular
solve does not reach 1e-14 on the single shell). Cases (order 1, knee law below the knee, uniform
0.05 T, the gauge-bias record's meshes): the single shell of initial mu_r 5e4 (S about 6e3) and the two nested shells
(S about 6e6). Rows: the default gauge-free solve (the reference of the gauge-bias record); at kappa 1e-12, 1e-11,
1e-10: the refresh forbidden, one forced stage, and the default (automatic). Per row: the largest relative difference
from the reference at the cavity's centre, in the outer wall and outside; the engine's estimate and warning; the
refresh record's stages (B change, estimate after the stage, seconds of the stage and of the estimate's solve); the
static solve's seconds.

Usage (with an MPI build on the path, as for the tests):

    python benchmarks/gauge_refresh_3d.py                 # writes benchmarks/records/gauge_refresh_3d.json
    python benchmarks/gauge_refresh_3d.py --cases single  # one case, to stdout and --record
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import gauge_bias_3d as GB  # noqa: E402

RECORD = ROOT / "benchmarks" / "records" / "gauge_refresh_3d.json"
KAPPAS = ("1e-12", "1e-11", "1e-10")
CASES = {"single": dict(shells=((GB.A, GB.B),)), "nested": dict(shells=GB.TWO)}
TIGHT = {"AXMP_SOLVER_TOL": "1e-14"}

_WORKER = r"""
import json, sys
import axionmultiphysics as axmp
d, pts, wd = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
r = axmp.Design(d).solve(wd, verbose=0)
s = r.sample([p[0] for p in pts.values()], [p[1] for p in pts.values()], [p[2] for p in pts.values()])
nl = r.data["static"].get("nonlinear", {})
out = {k: [s["Bx"][i], s["By"][i], s["Bz"][i]] for i, k in enumerate(pts)}
out["newton"] = {k: nl.get(k) for k in ("newton_iterations", "converged", "relative_residual")}
g = nl.get("gauge") or {}
out["estimate"] = g.get("estimated_relative_bias")
out["estimate_solve"] = g.get("solve")
out["refresh"] = nl.get("gauge_refresh")
out["warning"] = any(w.startswith("static.gauge_bias:") for w in r.data["warnings"])
out["static_s"] = r.data.get("timing", {}).get("static_s")
print("RESULT " + json.dumps(out))
"""


def design(shells, refresh=None, rtol=None) -> dict:
    d = GB.shell_design(5e4, (0.0, 0.0, 0.0), shells=shells)
    static = {}
    if refresh is not None:
        static["gauge_refresh"] = refresh
    if rtol is not None:
        static["newton_rtol"] = rtol
    if static:
        d["solver"] = {"static": static}
    else:
        d.pop("solver", None)
    return d


def solve(d: dict, pts: dict, env_extra: dict, work: Path) -> dict:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "1")
    for k in ("AXMP_GAUGE", "AXMP_AMS_SINGULAR", "AXMP_SOLVER_TOL"):
        env.pop(k, None)
    env.update(env_extra)
    t0 = time.time()
    p = subprocess.run([sys.executable, "-c", _WORKER, json.dumps(d), json.dumps(pts), str(work)], env=env,
                       capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if p.returncode != 0 or not lines:
        return {"ok": False, "error": (p.stderr or p.stdout)[-600:], "seconds": time.time() - t0}
    out = json.loads(lines[-1][7:])
    out.update(ok=True, seconds=time.time() - t0)
    return out


def measure(cases: dict, work: Path) -> dict:
    rec = {"cases": {}}
    for name, c in cases.items():
        shells = c["shells"]
        pts = GB.points((0.0, 0.0, 0.0), shells)
        w = work / name
        ref = solve(design(shells, refresh=2, rtol=1e-12), pts, TIGHT, w / "reference")
        rows = {"gauge_free_default": solve(design(shells, refresh=0), pts, {"AXMP_GAUGE": "0", "AXMP_AMS_SINGULAR": "1"},
                                            w / "gauge_free")}
        for k in KAPPAS:
            for label, refresh in (("forbidden", 0), ("one_stage", 1), ("automatic", None)):
                rows[f"{label}_{k}"] = solve(design(shells, refresh=refresh), pts, {"AXMP_GAUGE": k}, w / f"{label}_{k}")
        entry = {"points_m": pts, "reference": "kappa 1e-12, the refresh forced (gauge_refresh 2), AXMP_SOLVER_TOL "
                                                "1e-14, newton_rtol 1e-12", "reference_run": ref, "rows": {}}
        for label, run in rows.items():
            row = {"ok": run["ok"]}
            if run["ok"] and ref["ok"]:
                row["difference"] = {q: GB.bias(run, ref, [q]) for q in pts}
                row["difference"]["max"] = GB.bias(run, ref, list(pts))
                for k in ("estimate", "warning", "static_s", "newton"):
                    row[k] = run.get(k)
                rf = run.get("refresh") or {}
                row["refresh_stages"] = [{k: s.get(k) for k in ("newton_iterations", "B_change", "estimated_relative_bias",
                                                                "seconds", "estimate_seconds", "reason")}
                                         for s in rf.get("stages", [])]
                row["started_by"] = rf.get("started_by")
                row["estimate_solve_iterations"] = (run.get("estimate_solve") or {}).get("iterations")
            else:
                row["error"] = run.get("error") or ref.get("error")
            entry["rows"][label] = row
            print(name, label, {q: f"{v:.2e}" for q, v in row.get("difference", {}).items()}, "estimate",
                  row.get("estimate"), "warning", row.get("warning"), "stages", row.get("refresh_stages"),
                  "static_s", row.get("static_s"), flush=True)
        rec["cases"][name] = entry
    rec["description"] = ("benchmarks/gauge_refresh_3d.py: the 3D proximal gauge refresh against a converged reference "
                          "(tight gauged solve, the refresh forced); knee-law shells (mu_r 5e4) in a uniform 0.05 T, "
                          "order 1, mesh " + json.dumps(GB.MESH))
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", default=None, help="comma-separated: single, nested (default: both)")
    ap.add_argument("--work", default=None)
    ap.add_argument("--record", default=str(RECORD), help="the file to write")
    a = ap.parse_args()
    cases = {n: CASES[n] for n in a.cases.split(",")} if a.cases else CASES
    with tempfile.TemporaryDirectory() as tmp:
        rec = measure(cases, Path(a.work) if a.work else Path(tmp))
    out = Path(a.record)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
