"""Non-convergence as a results status in the Python and MCP consumers: Design.solve's multi-rank path accepts exit status 3 only together with a status file that
says "solved, not converged"; global_opt treats a non-converged solve of either engine as a failed evaluation; the MCP
worker's solve and sweep return the marked results with the status; the convergence helpers keep non-converged solves
out of their extrapolations and say so; sensitivities and the MCP optimizer refuse or skip such solves.

Most of this file needs no solve: it builds results documents of the engines' shape (section 5 of the specification)
or replaces the launcher of the multi-rank path by a stand-in that writes a given status file, copies given fields
and exits with a given status. The stand-in's fields come from one real in-process 3D solve (seconds).
"""
from __future__ import annotations

import copy
import json
import sys
import textwrap

import pytest

import axionmultiphysics as axmp
from axionmultiphysics import convergence as CV
from axionmultiphysics import global_opt as G
from axionmultiphysics import _mcp_worker as W

import _newton_cases as N

needs_3d = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")


# ------------------------------------------------------------------------------------- results documents (no solve)
def results_2d(converged: bool = True, reason: str = "iteration_cap") -> dict:
    d = {"design": {"name": "d"}, "linear": False, "warnings": [],
         "mesh": {"elements": 10, "dofs": 20, "order": 2},
         "coupling": {"Psi_SI_H_T_m2": 1.0, "L_p_H": 1e-6, "W_mag_J": 2.0},
         "fields": {"B_max_T": 1.0}, "benchmarks": [{"name": "b", "F_over_F_req": 1.0}],
         "checks": [{"name": "static poloidal solve", "converged": converged, "newton_iterations": 3,
                     "relative_residual": 1e-12 if converged else 0.1}],
         "static": {"poloidal": {"solver": {"converged": converged, "newton_iterations": 3}},
                    "nonlinear": {"converged": converged, "newton_iterations": 3}}}
    if not converged:
        mark(d, reason)
    return d


def results_3d(converged: bool = True, reason: str = "iteration_cap") -> dict:
    d = {"design": {"name": "d", "symmetry": "3d"}, "linear": False, "warnings": [],
         "mesh": {"elements": 10, "dofs": 20, "order": 1, "mpi_ranks": 1},
         "coupling": {"Psi_SI_H_T_m2": 1.0, "L_p_H": 1e-6, "W_mag_J": 2.0}, "fields": {"B_max_T": 1.0},
         "benchmarks": [{"name": "b", "F_over_F_req": 1.0}], "checks": {},
         "static": {"nonlinear": {"converged": converged, "newton_iterations": 40, "relative_residual": 1e-11 if
                                  converged else 0.3}}}
    if not converged:
        mark(d, reason)
    return d


def mark(d: dict, reason: str):
    d["status"] = "not_converged"
    d["static"]["nonlinear"]["reason"] = reason
    for k in ("coupling", "fields"):
        d[k]["status"] = "not_converged"
    for b in d["benchmarks"]:
        b["status"] = "not_converged"
    d["warnings"].insert(0, N.NOT_CONVERGED_PREFIX.format(reason=reason) + ": every derived output is marked")


class Fake:
    """What the consumers read of a Results object."""

    def __init__(self, data: dict):
        self.data = data
        self.Psi, self.L_p, self.g = 1.0, 1e-6, 0.5

    def benchmark(self, name):
        return self.data["benchmarks"][0]


# ================================================================================================= global_opt
@pytest.mark.parametrize("which", ["2d", "3d"])
def test_global_opt_check_newton_sees_both_engines(which):
    """A non-converged solve of either engine is a failed evaluation naming the reason; before this change only the
    axisymmetric check was read, so a 3D one passed silently."""
    make = results_2d if which == "2d" else results_3d
    G._check_newton(Fake(make(True)))
    for reason in ("iteration_cap", "line_search_collapsed", "continuation_step_underflow"):
        with pytest.raises(RuntimeError) as ei:
            G._check_newton(Fake(make(False, reason)))
        assert reason in str(ei.value), str(ei.value)


def test_global_opt_check_newton_reads_the_status():
    """The top-level status alone (a law_out_of_range state, a toroidal secant cap) is enough."""
    d = results_2d(True)
    d["status"] = "law_out_of_range"
    with pytest.raises(RuntimeError, match="law_out_of_range"):
        G._check_newton(Fake(d))
    d = results_2d(True)
    d["status"] = "not_converged"
    d["static"]["toroidal"] = {"solver": {"converged": False, "reason": "iteration_cap"}}
    with pytest.raises(RuntimeError, match="iteration_cap"):
        G._check_newton(Fake(d))


# ============================================================================================ the MCP worker
def test_mcp_compact_carries_the_status():
    """The worker's summary of a solve (job_solve, and through it the MCP solve_design tool) carries status and
    reason when the solve did not converge, and neither key otherwise."""
    out = W.compact(Fake(results_3d(False, "line_search_collapsed")))
    assert out["status"] == "not_converged" and out["reason"] == "line_search_collapsed", out
    assert out["warnings"][0].startswith(N.NOT_CONVERGED_PREFIX.format(reason="line_search_collapsed"))
    out = W.compact(Fake(results_2d(True)))
    assert "status" not in out and "reason" not in out, out


def test_mcp_sweep_rows_carry_the_status(tmp_path, monkeypatch):
    """job_sweep (the MCP sweep tool): a row whose solve did not converge carries status and reason; the others are
    unchanged."""
    outcomes = iter([results_2d(True), results_2d(False, "iteration_cap"), results_2d(True)])
    monkeypatch.setattr(axmp.Design, "solve", lambda self, *a, **k: Fake(next(outcomes)))
    job = {"design": N.axi_sphere("knee", 1.0), "benchmark": "b", "values": [0.5, 1.0, 1.5], "parameter": "B0",
           "workdir": str(tmp_path)}
    job["design"]["parameters"] = {"B0": 1.0}
    monkeypatch.setattr(W, "progress", lambda *a, **k: None)
    out = W.job_sweep(job)
    rows = out["rows"]
    assert [r.get("status") for r in rows] == [None, "not_converged", None], rows
    assert rows[1]["reason"] == "iteration_cap" and "reason" not in rows[0], rows


# =========================================================================================== convergence helpers
def test_h_study_leaves_non_converged_solves_out(tmp_path, monkeypatch):
    """h_study: a factor whose solve did not converge is kept in `rows` with its status and reason, left out of the
    extrapolation, and named in `warnings`."""
    data = {1.0: results_2d(True), 0.5: results_2d(False, "iteration_cap"), 0.25: results_2d(True)}
    for f, d in data.items():
        d["mesh"]["dofs"] = int(1000 / f ** 2)
        d["coupling"]["L_p_H"] = 1e-6 * (1 + 0.01 * f ** 2)

    def fake_solve(self, workdir=None, *a, **k):
        f = float(str(workdir).rsplit("h_", 1)[1])
        return Fake(copy.deepcopy(data[f]))

    monkeypatch.setattr(axmp.Design, "solve", fake_solve)
    d = N.axi_sphere("knee", 1.0)
    out = CV.h_study(axmp.Design(d), [1.0, 0.5, 0.25], tmp_path)
    by = {r["factor"]: r for r in out["rows"]}
    assert by[0.5]["status"] == "not_converged" and by[0.5]["reason"] == "iteration_cap", by[0.5]
    assert "status" not in by[1.0] and "status" not in by[0.25]
    assert any("0.5" in w and "not converge" in w for w in out["warnings"]), out["warnings"]
    # two converged rows are not enough for the three-point extrapolation: nothing is extrapolated through the bad row
    assert out["extrapolation"] == {}, out["extrapolation"]


# ============================================================ Design.solve's multi-rank path, stand-in
FAKE_LAUNCHER = textwrap.dedent(r"""
    import json, os, shutil, sys
    cfg = json.loads(os.environ["FAKE_AXMP_CONFIG"])
    a = sys.argv[1:]
    wd, status = a[a.index("-o") + 1], a[a.index("--status-file") + 1]
    if os.path.isdir(cfg["fields"]):
        shutil.copytree(cfg["fields"], os.path.join(wd, "fields"))
    shutil.copy(cfg["results"], os.path.join(wd, "results.json"))
    with open(status, "w") as f:
        json.dump(cfg["status"], f)
    print(json.dumps(cfg["status"]))
    sys.exit(cfg["exit"])
""")


def _saved(root, name: str, doc: dict) -> dict:
    res = axmp.Design(doc).solve(root / name, verbose=0)
    res.save(root / name / "saved_fields")
    return {"fields": str(root / name / "saved_fields"), "results": str(root / name / "results.json"),
            "data": res.data}


@pytest.fixture(scope="module")
def saved_ok(tmp_path_factory):
    """Fields and results of a real in-process 3D solve that converged."""
    return _saved(tmp_path_factory.mktemp("saved_ok"), "ok", N.case_3d("sphere_knee_1_coarse"))


@pytest.fixture(scope="module")
def saved_nc(tmp_path_factory):
    """Fields and results of a real in-process 3D solve that did not converge (capped, continuation off)."""
    doc = N.with_solver(N.case_3d("sphere_knee_1_coarse"), max_iterations=1, continuation=N.no_continuation())
    return _saved(tmp_path_factory.mktemp("saved_nc"), "nc", doc)


def fake_solve(tmp_path, monkeypatch, saved: dict, exit_status: int, status: dict, name: str):
    script = tmp_path / "fake_launcher.py"
    script.write_text(FAKE_LAUNCHER)
    monkeypatch.setenv("FAKE_AXMP_CONFIG", json.dumps({"fields": saved["fields"], "results": saved["results"],
                                                       "status": status, "exit": exit_status}))
    d = N.case_3d("sphere_knee_1_coarse")
    return axmp.Design(d).solve(tmp_path / name, verbose=0, mpi_ranks=2, launcher=f"{sys.executable} {script}")


@needs_3d
def test_exit_status_3_with_a_not_converged_status_returns_results(tmp_path, monkeypatch, saved_nc):
    """Exit 3 and rank 0's status "not_converged": the results are loaded and returned with the status exposed."""
    st = {"ok": True, "status": "not_converged", "reason": "iteration_cap", "results": "results.json",
          "warnings": saved_nc["data"]["warnings"]}
    res = fake_solve(tmp_path, monkeypatch, saved_nc, 3, st, "a")
    assert res.status == "not_converged" and res.converged is False and res.reason == "iteration_cap"
    N.assert_marked_not_converged(res.data, "iteration_cap")


@needs_3d
@pytest.mark.parametrize("exit_status,status,why", [
    (3, {"ok": True, "results": "results.json"}, "exit 3 without a not-converged status"),
    (0, {"ok": True, "status": "not_converged", "reason": "iteration_cap", "results": "results.json"},
     "a not-converged status with exit 0 (a rank exited 0 while rank 0 reported non-convergence)"),
    (1, {"ok": True, "status": "not_converged", "reason": "iteration_cap", "results": "results.json"},
     "exit 1 after rank 0 reported a not-converged solve"),
    (3, {"ok": True, "status": "converged", "results": "results.json"}, "exit 3 with a converged status"),
], ids=["3-no-status", "0-not-converged", "1-not-converged", "3-converged"])
def test_inconsistent_exit_and_status_raise(tmp_path, monkeypatch, saved_ok, exit_status, status, why):
    """Anything but (3, not_converged) or (0, converged) after rank 0 reported success is not accepted silently
    (the decision is taken on the exit status and the status file, before any field is loaded)."""
    with pytest.raises(axmp.AxionMultiPhysicsError) as ei:
        fake_solve(tmp_path, monkeypatch, saved_ok, exit_status, status, f"x{exit_status}")
    assert f"exit {exit_status}" in str(ei.value), (why, str(ei.value))


@needs_3d
def test_exit_0_with_a_converged_status_is_unchanged(tmp_path, monkeypatch, saved_ok):
    st = {"ok": True, "results": "results.json", "warnings": saved_ok["data"]["warnings"]}
    res = fake_solve(tmp_path, monkeypatch, saved_ok, 0, st, "c")
    assert res.status == "converged" and res.converged is True and res.reason is None
    N.assert_not_marked(res.data)


@needs_3d
def test_mcp_worker_solve_returns_a_not_converged_3d_solve(tmp_path, monkeypatch):
    """The worker's solve job of a non-converged 3D design (in-process) returns ok with the status, the reason and
    the marked summary: an agent sees the results and why they are not trustworthy."""
    monkeypatch.setattr(W, "progress", lambda *a, **k: None)
    job = {"design": N.with_solver(N.case_3d("sphere_knee_1_coarse"), max_iterations=1,
                                   continuation=N.no_continuation()),
           "workdir": str(tmp_path / "w"), "name": "nc", "scene": False}
    out = W.job_solve(job)
    assert out["ok"] is True and out["status"] == "not_converged" and out["reason"] == "iteration_cap", out
    assert out["warnings"][0].startswith(N.NOT_CONVERGED_PREFIX.format(reason="iteration_cap")), out["warnings"]
    if out.get("coupling"):
        assert out["coupling"].get("status") == "not_converged", out["coupling"]


# ============================================================== derivatives and optimizers of non-converged solves
def _capped_knee_sphere() -> dict:
    d = N.with_solver(N.axi_sphere("knee", 1.0), max_iterations=1, continuation=N.no_continuation())
    d["parameters"] = {"B0": 1.0}
    return d


def test_sensitivities_refuse_a_non_converged_solve(tmp_path):
    """Finite-difference sensitivities (Results.sensitivities, and through it the MCP sensitivities job and the
    adjoint optimizer's evaluations) of a solve that did not converge are refused with the reason: a difference of
    non-converged solves is not a derivative."""
    res = axmp.Design(_capped_knee_sphere()).solve(workdir=str(tmp_path / "s"), verbose=0)
    assert res.status == "not_converged", res.status
    with pytest.raises(axmp.AxionMultiPhysicsError,
                       match=r"the design's static nonlinear solve did not converge \(iteration_cap\)"):
        res.sensitivities(params=["B0"], objectives=["Psi"], method="fd_remesh")


def test_axmp_sensitivities_refuses_a_non_converged_solve(tmp_path):
    """`axmp sensitivities` with a finite-difference method exits 1 with the refusal (it used to exit 0 with
    derivatives of a non-converged solve and no status)."""
    doc = N.write_doc(_capped_knee_sphere(), tmp_path / "d.json")
    p = N.run_cli(["sensitivities", doc, "-o", tmp_path / "out", "--method", "fd_remesh", "--param", "B0",
                   "--objective", "Psi"])
    assert p.returncode == 1, (p.returncode, p.stdout[-800:], p.stderr[-800:])
    out = json.loads(p.stdout)
    assert out["ok"] is False and "the design's static nonlinear solve did not converge (iteration_cap)" in \
        out["error"], out


def test_mcp_optimize_counts_a_non_converged_solve_as_a_failed_evaluation(tmp_path, monkeypatch):
    """job_optimize (the MCP optimize tool): a solve that did not converge is a failed evaluation (recorded with its
    status, never given a value); when every solve fails the job says so."""
    monkeypatch.setattr(axmp.Design, "solve", lambda self, *a, **k: Fake(results_2d(False, "iteration_cap")))
    monkeypatch.setattr(W, "progress", lambda *a, **k: None)
    monkeypatch.setattr(W, "metric", lambda *a, **k: pytest.fail("a non-converged solve was given a value"))
    d = N.axi_sphere("knee", 1.0)
    d["parameters"] = {"B0": 1.0}
    job = {"design": d, "free": {"B0": [0.5, 1.5]}, "max_evals": 3, "workdir": str(tmp_path), "metric": "F",
           "benchmark": "b"}
    with pytest.raises(RuntimeError, match="every evaluation failed") as e:
        W.job_optimize(job)
    assert "did not converge (iteration_cap)" in str(e.value) and "not_converged" in str(e.value), str(e.value)
