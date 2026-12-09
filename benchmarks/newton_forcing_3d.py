"""The largest forcing term of inexact Newton in the 3D static solve (`solver.static.linear.tolerance:
"eisenstat_walker"`): Eisenstat and Walker's eta_max = 0.9 against 0.1, 3e-2, the default 1e-2 and 1e-3
(`solver.static.linear.eta_max`; the first forcing term of a stage is the same value). A solve whose inexact stages
do not converge runs them again with fixed-tolerance steps (the fallback): the table says after how many inexact
steps.

The designs are the study's (benchmarks/newton_cost_3d.py): the spherical shell with a sharp knee at mu_r 5e4 at and
beyond its knee (order 1), the smooth law at mu_r 5e4 at and beyond its knee (order 2), the winding-driven core at its
knee. Each run is the study's `ew` cell of the case with `eta_max` set, on 8 ranks.

    python benchmarks/newton_forcing_3d.py run DIR [--budget-min M] [--timeout-min T] [--cores N]
    python benchmarks/newton_forcing_3d.py collect DIR     # benchmarks/records/newton_forcing_3d.json + a table
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import newton_cost_3d as study  # noqa: E402

REC = ROOT / "benchmarks" / "records" / "newton_forcing_3d.json"
DOC = ROOT / "docs" / "validation" / "ams_robustness.md"
BEGIN, END = "<!-- newton_forcing_3d:begin -->", "<!-- newton_forcing_3d:end -->"
FORMAT = "axionmultiphysics.newton_forcing_3d/1"
CASES = ["shell_knee_50000_deep_o1", "shell_knee_50000_knee_o1", "shell_smooth_50000_knee", "shell_smooth_50000_deep",
         "core_knee_knee"]
ETA_MAX = ["0.9", "0.1", "0.03", "0.01", "0.001"]
RANKS = 8


def runs() -> list[str]:
    return [f"{c}/eta{e}" for e in ETA_MAX for c in CASES]


def run_one(root: Path, run: str) -> dict:
    import axionmultiphysics as axmp
    case, eta = run.split("/")
    doc, _, kind = study.design_of(f"{case}/ew/np{RANKS}")
    doc["solver"]["static"]["linear"]["eta_max"] = float(eta[3:])
    limit = float(os.environ.get("NEWTON_FORCING_TIMEOUT", "0"))
    if limit > 0:
        os.environ["AXMP_MPI_TIMEOUT"] = str(max(60.0, limit - 45.0))
    w = root / run.replace("/", "__")
    w.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        res = axmp.Design(doc).solve(w / "run", verbose=2, mpi_ranks=RANKS, self_force=False)
        out = study.summarize(res, f"{case}/ew/np{RANKS}", kind, time.time() - t0, 0)
    except Exception as e:  # a time-out is a result
        msg = f"{type(e).__name__}: {e}"
        out = {"error": "timeout" if "exceeded AXMP_MPI_TIMEOUT" in msg else msg[:2000], "wall_seconds": time.time() - t0}
    out["run"] = run
    out["eta_max"] = float(eta[3:])
    out["revision"] = os.environ.get("NEWTON_COST_REVISION")
    out["machine"] = os.environ.get("NEWTON_COST_MACHINE")
    (w / "summary.json").write_text(json.dumps(out, indent=1))
    return out


def run(root: Path, cores: int, budget_s: float, timeout_s: float, only: str = "") -> None:
    root.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("NEWTON_COST_REVISION"):   # the code's revision (set it when running from an export)
        rev = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"], capture_output=True, text=True)
        os.environ["NEWTON_COST_REVISION"] = rev.stdout.strip() or "unknown"
    pending = [r for r in runs() if re.search(only, r) and not (root / r.replace("/", "__") / "summary.json").exists()]
    t0, running = time.time(), {}
    while pending or running:
        while pending and len(running) < cores // RANKS and time.time() - t0 + timeout_s <= budget_s:
            r = pending.pop(0)
            log = open(root / (r.replace("/", "__") + ".log"), "w")
            p = subprocess.Popen([sys.executable, __file__, "one", str(root), r], stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, env={**os.environ, "NEWTON_FORCING_TIMEOUT": str(timeout_s)})
            running[r] = (p, time.time(), log)
            print(f"{time.time() - t0:7.0f} s start {r}", flush=True)
        for r, (p, ts, log) in list(running.items()):
            if p.poll() is not None or time.time() - ts > timeout_s:
                if p.poll() is None:
                    os.killpg(p.pid, 9)
                    p.wait()
                    w = root / r.replace("/", "__")
                    w.mkdir(parents=True, exist_ok=True)
                    (w / "summary.json").write_text(json.dumps({"run": r, "error": "timeout",
                                                                "wall_seconds": time.time() - ts}))
                log.close()
                del running[r]
                print(f"{time.time() - t0:7.0f} s end   {r}", flush=True)
        if not running and pending and time.time() - t0 + timeout_s > budget_s:
            break
        time.sleep(2)


def collect(root: Path) -> dict:
    out = {}
    for p in sorted(root.glob("*/summary.json")):
        s = json.loads(p.read_text())
        keep = ("run", "eta_max", "error", "converged", "reason", "total_newton_iterations", "stages",
                "static_seconds", "krylov_total", "cost_in_linear_solves", "dofs", "ranks", "wall_seconds", "revision",
                "machine")
        out[s["run"]] = {k: s[k] for k in keep if k in s}
        fb = ((s.get("linear") or {}).get("fallback") or {})
        out[s["run"]]["fallback"] = bool(fb.get("solve")) or fb.get("stages", 0) > 0
        out[s["run"]]["fallback_discarded_steps"] = fb.get("discarded_steps", 0)
    return {"format": FORMAT, "runs": out}


def markdown(rec: dict) -> str:
    rows = [BEGIN, "", f"Generated by `benchmarks/newton_forcing_3d.py collect --doc` from "
            f"`benchmarks/records/newton_forcing_3d.json`: the `ew` cell of each case with `solver.static.linear.eta_max` "
            f"(the largest and the first forcing term), {RANKS} MPI ranks: Newton steps kept, stages, Krylov iterations of "
            f"every solve of the run (a fallback's included), static time, and whether the inexact run fell back to "
            f"fixed-tolerance steps, after how many inexact steps (a run is stopped after 8 minutes: timeout).", "",
            "| case | " + " | ".join(f"eta_max {e}" for e in ETA_MAX) + " |", "|---|" + "---|" * len(ETA_MAX)]
    for c in CASES:
        cells = []
        for e in ETA_MAX:
            s = rec["runs"].get(f"{c}/eta{e}")
            if s is None:
                cells.append("not run")
            elif "error" in s:
                cells.append("timeout" if s["error"] == "timeout" else "error")
            elif not s.get("converged"):
                fb = (f"; after {s['fallback_discarded_steps']} inexact steps, with fixed-tolerance steps"
                      if s.get("fallback") else "")
                cells.append(f"not converged ({s.get('reason')}): {s['total_newton_iterations']} steps, "
                             f"{s['stages']} stages, {s['static_seconds']:.0f} s{fb}")
            else:
                fb = (f"; after {s['fallback_discarded_steps']} inexact steps, with fixed-tolerance steps"
                      if s.get("fallback") else "")
                cells.append(f"{s['total_newton_iterations']} steps, {s['stages']} stage(s), "
                             f"{s['krylov_total']} Krylov, {s['static_seconds']:.0f} s{fb}")
        rows.append(f"| {c} | " + " | ".join(cells) + " |")
    revs = sorted({str(s.get("revision")) for s in rec["runs"].values()})
    machines = sorted({str(s.get("machine") or "lr7") for s in rec["runs"].values()})
    rows += ["", f"Code revision of the runs: {', '.join(revs)}; machine: {', '.join(machines)}.", "", END]
    return "\n".join(rows)


def doc_section(text: str) -> str | None:
    if BEGIN not in text or END not in text:
        return None
    return text[text.index(BEGIN):text.index(END) + len(END)]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("dir")
    p.add_argument("--budget-min", type=float, default=23.0)
    p.add_argument("--timeout-min", type=float, default=8.0)
    p.add_argument("--cores", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 1)))
    p.add_argument("--only", default="")
    p = sub.add_parser("one")
    p.add_argument("dir")
    p.add_argument("run")
    p = sub.add_parser("collect")
    p.add_argument("dir")
    p.add_argument("--doc", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(Path(a.dir), a.cores, a.budget_min * 60, a.timeout_min * 60, a.only)
    elif a.cmd == "one":
        run_one(Path(a.dir), a.run)
    else:
        rec = collect(Path(a.dir))
        REC.write_text(json.dumps(rec, indent=1) + "\n")
        md = markdown(rec)
        print(md)
        if a.doc:
            text = DOC.read_text()
            old = doc_section(text)
            DOC.write_text(text.replace(old, md) if old else text.rstrip("\n") + "\n\n" + md + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
