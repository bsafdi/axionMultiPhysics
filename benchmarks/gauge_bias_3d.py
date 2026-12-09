"""Gauge bias of the 3D static solve with a background and iron: measurement, and the engine's one-solve estimate.

The 3D static engine adds a gauge mass eps_e = kappa nu_e / h_e^2 to the curl-curl operator (AMS needs it; kappa is
AXMP_GAUGE, default 1e-12). To first order in kappa the mass is a current -eps u in the equation for the reaction
potential u. Wherever the reaction cancels the background (a shielded volume), u is close to -A_bg, so that current
flows in the shielded volume's own vacuum and biases its small field: for a spherical cavity of radius a shielded by a
factor S in a uniform field, the bias of the cavity field is (1/5) kappa S (a/h)^2 (h the cavity's element size). The
engine estimates the bias of every solve with a background and a nonlinear law by one more linear solve with the
converged tangent, K_T du = -M_eps u, and reports |curl du| against |B_tot| over each region and each shielded patch
(the patch's elements of one material class) in static.nonlinear.gauge; the warning static.gauge_bias fires above
1e-6.

This script measures the bias against gauge-free solves (AXMP_GAUGE=0 with AMS's singular mode, the reference of
tests/test_3d.py::test_gauge_regularization_does_not_change_the_results) and records the engine's estimate beside it:
spherical iron shells (knee law, B_sat 1.5 T, driven below the knee by a uniform 0.05 T background), order 1 --

- mu_r 5e4 centred on the z axis; the same displaced to (0.3, 0, 0); mu_r 1e3 centred (S about 100);
- mu_r 5e4 on a mesh of half the surface size; mu_r 5e4 with the cavity named and meshed at 0.01 m (a refined cavity);
- the linear material of mu_r 5e4 (no law: no engine estimate; its bias shows that the iron's own mass is not the
  mechanism);
- two nested shells (0.08-0.09 m and 0.14-0.15 m), mu_r 5e4: S about 6e6, the case a fitted model missed.

Each at kappa = 1e-12, 1e-11, 1e-10 and gauge-free, with the gauge refresh forbidden (solver.static.gauge_refresh
0): the engine would otherwise remove the bias it measures wherever its estimate exceeds the threshold. The observed quantity is B at the cavity centre, in the outer
wall and outside; the bias is the largest relative vector difference from the gauge-free solve (the cavity's, in
every case). If a gauge-free solve fails, the reference is the linear extrapolation of the two smallest kappa (the
record says which).

Usage (with an MPI build on the path, as for the tests):

    python benchmarks/gauge_bias_3d.py            # writes benchmarks/records/gauge_bias_3d.json
    python benchmarks/gauge_bias_3d.py --quick    # the centred mu_r 5e4 shell only, no record written
    python benchmarks/gauge_bias_3d.py --cases two_shells_mu5e4 --record part.json   # some cases, to another file
    python benchmarks/gauge_bias_3d.py --merge part1.json part2.json                 # the record from parts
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
RECORD = ROOT / "benchmarks" / "records" / "gauge_bias_3d.json"
KAPPAS = ("1e-12", "1e-11", "1e-10")
THRESHOLD = 1e-6  # the engine's: static.gauge_bias fires when its estimate exceeds it
A, B, B0 = 0.12, 0.15, 0.05          # shell radii (m) and background (T): the wall stays far below the knee
MESH = {"size": 0.12, "surface_size": 0.03, "order": 1}
MESH_FINE = {"size": 0.12, "surface_size": 0.015, "order": 1}


def shell_design(mu_r: float, center, mesh=None, kind="knee", cavity_size=None, shells=((A, B),)) -> dict:
    sph = lambda r: {"sphere": {"center": list(center), "radius": r}}
    mat = {"kind": "iron", "bh": "knee", "mu_r": float(mu_r), "B_sat": 1.5} if kind == "knee" else \
        {"kind": "linear", "mu_r": float(mu_r)}
    regions = [{"name": f"shell{i}" if len(shells) > 1 else "shell", "solid": {"difference": [sph(b), sph(a)]},
                "material": "fe"} for i, (a, b) in enumerate(shells)]
    if cavity_size:
        regions.append({"name": "cavity", "solid": sph(shells[0][0]), "material": "vac", "mesh_size": cavity_size})
    # the automatic gauge refresh is forbidden: this measures the bias it would remove
    return {"schema": "axionmultiphysics.design/1", "name": "gauge_bias_shell", "symmetry": "3d",
            "description": "Spherical iron shell(s) in a uniform background: the gauge-bias measurement of "
                           "benchmarks/gauge_bias_3d.py.",
            "materials": {"fe": mat, "vac": {"kind": "vacuum"}}, "regions": regions,
            "background": {"type": "uniform", "Bz": B0}, "mesh": dict(mesh or MESH),
            "solver": {"static": {"gauge_refresh": 0}}}


def points(center, shells=((A, B),)):
    cx, cy, cz = center
    a, b = shells[-1]
    return {"cavity": (cx, cy, cz), "wall": (cx + 0.5 * (a + b), cy, cz), "outside": (cx, cy, cz + 0.25)}


TWO = ((0.08, 0.09), (0.14, 0.15))
CASES = {
    "mu5e4_centred": dict(mu_r=5e4, center=(0.0, 0.0, 0.0)),
    "mu5e4_displaced": dict(mu_r=5e4, center=(0.3, 0.0, 0.0)),
    "mu1e3_centred": dict(mu_r=1e3, center=(0.0, 0.0, 0.0)),
    "mu5e4_centred_fine": dict(mu_r=5e4, center=(0.0, 0.0, 0.0), mesh=MESH_FINE),
    "mu5e4_cavity_refined": dict(mu_r=5e4, center=(0.0, 0.0, 0.0), cavity_size=0.01),
    "mu5e4_linear": dict(mu_r=5e4, center=(0.0, 0.0, 0.0), kind="linear"),
    "two_shells_mu5e4": dict(mu_r=5e4, center=(0.0, 0.0, 0.0), shells=TWO),
}

_WORKER = r"""
import json, sys
import axionmultiphysics as axmp
d, pts, wd = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
r = axmp.Design(d).solve(wd, verbose=0)
s = r.sample([p[0] for p in pts.values()], [p[1] for p in pts.values()], [p[2] for p in pts.values()])
nl = r.data["static"].get("nonlinear", {})
out = {k: [s["Bx"][i], s["By"][i], s["Bz"][i]] for i, k in enumerate(pts)}
out["newton"] = {k: nl.get(k) for k in ("newton_iterations", "converged", "relative_residual")}
g = nl.get("gauge")
out["gauge"] = None if g is None else {k: g.get(k) for k in ("kappa", "estimated_relative_bias", "threshold", "region",
                                                              "r_m", "z_m", "regions")}
out["warning"] = any(w.startswith("static.gauge_bias:") for w in r.data["warnings"])
out["max_relative_residual"] = r.data.get("solver", {}).get("max_relative_residual")
print("RESULT " + json.dumps(out))
"""


def solve(design: dict, pts: dict, kappa: str, work: Path) -> dict:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    if kappa == "0":
        env.update(AXMP_GAUGE="0", AXMP_AMS_SINGULAR="1")
    else:
        env["AXMP_GAUGE"] = kappa
        env.pop("AXMP_AMS_SINGULAR", None)
    wd = work / f"k{kappa}"
    t0 = time.time()
    p = subprocess.run([sys.executable, "-c", _WORKER, json.dumps(design), json.dumps(pts), str(wd)], env=env,
                       capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if p.returncode != 0 or not lines:
        return {"ok": False, "error": (p.stderr or p.stdout)[-600:], "seconds": time.time() - t0}
    out = json.loads(lines[-1][7:])
    out.update(ok=True, seconds=time.time() - t0)
    return out


def bias(run: dict, ref: dict, keys) -> float:
    worst = 0.0
    for k in keys:
        a, b = run[k], ref[k]
        nb = math.sqrt(sum(x * x for x in b))
        worst = max(worst, math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) / nb)
    return worst


def measure(cases: dict, work: Path) -> dict:
    rec = {"cases": {}}
    for name, c in cases.items():
        shells = c.get("shells", ((A, B),))
        d = shell_design(c["mu_r"], c["center"], c.get("mesh"), c.get("kind", "knee"), c.get("cavity_size"), shells)
        pts = points(c["center"], shells)
        runs = {k: solve(d, pts, k, work / name) for k in ("0",) + KAPPAS}
        if runs["0"]["ok"]:
            ref, ref_kind = runs["0"], "gauge-free solve (AXMP_GAUGE=0, AXMP_AMS_SINGULAR=1)"
        else:  # linear extrapolation kappa -> 0 from the two smallest kappa
            k1, k2 = float(KAPPAS[0]), float(KAPPAS[1])
            r1, r2 = runs[KAPPAS[0]], runs[KAPPAS[1]]
            ref = {k: [(k2 * x - k1 * y) / (k2 - k1) for x, y in zip(r1[k], r2[k])] for k in pts}
            ref_kind = "linear extrapolation to kappa = 0 (the gauge-free solve failed)"
        entry = {"design": {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}, "points_m": pts,
                 "reference": ref_kind, "runs": runs, "bias": {}, "estimate": {}, "warning": {}}
        for k in KAPPAS:
            if not runs[k]["ok"]:
                continue
            entry["bias"][k] = {q: bias(runs[k], ref, [q]) for q in pts}
            entry["bias"][k]["max"] = bias(runs[k], ref, list(pts))
            g = runs[k].get("gauge")
            entry["estimate"][k] = None if g is None else g["estimated_relative_bias"]
            entry["warning"][k] = runs[k].get("warning")
        b1, b2, b3 = (entry["bias"].get(k, {}).get("max") for k in KAPPAS)
        entry["linearity_ratio_1e-11_over_1e-12"] = (b2 / b1) if b1 and b2 else None
        entry["linearity_ratio_1e-10_over_1e-11"] = (b3 / b2) if b2 and b3 else None
        e3 = entry["estimate"].get(KAPPAS[2])
        entry["estimate_over_bias_1e-10"] = (e3 / b3) if e3 is not None and b3 else None
        rec["cases"][name] = entry
        print(name, {k: entry["bias"].get(k, {}).get("max") for k in KAPPAS}, "estimate", entry["estimate"],
              "warning", entry["warning"], "reference:", ref_kind, flush=True)
    rec["threshold"] = THRESHOLD
    rec["threshold_text"] = ("A design with a background and a nonlinear law carries the warning static.gauge_bias when "
                             "the engine's first-order estimate of the bias (one linear solve with the converged tangent, "
                             "K_T du = -M_eps u; |curl du| against |B_tot| per region and per shielded patch, over the "
                             "patch's elements of one material class) exceeds 1e-6; static.nonlinear.gauge always reports "
                             "the estimate, where it is largest and kappa.")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--work", default=None)
    ap.add_argument("--cases", default=None, help="comma-separated case names (default: all)")
    ap.add_argument("--record", default=str(RECORD), help="the file to write")
    ap.add_argument("--merge", nargs="+", default=None, help="write the record from these partial records")
    a = ap.parse_args()
    if a.merge:
        parts = [json.loads(Path(f).read_text()) for f in a.merge]
        rec = dict(parts[0])
        rec["cases"] = {n: e for part in parts for n, e in part["cases"].items()}
        rec["cases"] = {n: rec["cases"][n] for n in CASES if n in rec["cases"]}
        Path(a.record).write_text(json.dumps(rec, indent=1) + "\n")
        print("wrote", a.record, "with", list(rec["cases"]))
        return 0
    cases = {"mu5e4_centred": CASES["mu5e4_centred"]} if a.quick else CASES
    if a.cases:
        cases = {n: CASES[n] for n in a.cases.split(",")}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(a.work) if a.work else Path(tmp)
        rec = measure(cases, work)
    rec["description"] = ("benchmarks/gauge_bias_3d.py: relative bias of the 3D static fields from the gauge mass against "
                          "gauge-free solves, and the engine's one-solve estimate; iron shells (knee law, B_sat 1.5 T, "
                          "below the knee; one linear twin), uniform background 0.05 T, order 1, mesh " + json.dumps(MESH))
    print(json.dumps({n: {"bias_1e-12": e["bias"].get("1e-12", {}).get("max"), "estimate_1e-12": e["estimate"].get("1e-12"),
                          "estimate_over_bias_1e-10": e["estimate_over_bias_1e-10"]} for n, e in rec["cases"].items()},
                     indent=1))
    if not a.quick:
        out = Path(a.record)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1) + "\n")
        print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
