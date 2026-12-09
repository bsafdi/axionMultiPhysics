"""Magnetic-law plug-ins: the guards that the first review found untested or escapable.

- The SHA-256 pin covers the bytes the dynamic loader maps: the library is read once into a sealed copy, hashed, and
  that copy is loaded; a file replaced between the read and the load (the test hook AXMP_TEST_PLUGIN_LOAD_PAUSE holds
  the window open) does not run.
- A plug-in that does not declare thread safety is evaluated by one thread at a time whoever calls it, also after the
  solve (a scene at another thread count).
- The solvers that do not load plug-ins (cross-section, the full wave of an imported mesh) refuse them.
- Laws that fail in one part only: a tangent that is not finite at a finite residual (3D: not handed to the Krylov
  solver, law_not_finite), an energy that is not finite (the toroidal energy correction), and the RF problems after a
  toroidal law_not_finite (the initial permeability, finite results).
- The load-time evaluations of a plug-in do not depend on the design (the engine's evaluations ask for their part only).
- The MCP server refuses a design that names a plug-in unless it was started with --accept-plugin-designs.
- A plug-in takes the small-signal model and the curve kind of an object law.
- A plug-in without thread safety is locked by its library: two materials of one library are never evaluated at once.
- After a 2D or 3D law_not_finite at a state where the law is NaN, the pickup and the windings' incremental inductances
  take the iron's initial permeability (finite, equal to a run far below the knee); the other outputs that evaluate the
  law there are null, exactly those (2D).

The plug-ins, helpers and designs are those of tests/test_magnetic_law_plugins.py.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

import axionmultiphysics as axmp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_magnetic_law_plugins import (  # noqa: E402  (helpers and the plug-ins fixture, no tests)
    BEYOND_T, FLAG, OPENMP, all_finite, axmp_exe, differences, g0, last_stats, needs_3d, newton_cases, plugin_bh,
    null_paths, plugins, read_marker, solve, sphere_2d, sphere_2d_fine, sphere_3d, toroidal_block, toroidal_flux,
    with_object_knee, with_plugin, with_solver)

__all__ = ["plugins"]


# ------------------------------------------------------------------------------------------ 1. the pinned bytes
def test_the_pinned_bytes_are_the_bytes_loaded(plugins, tmp_path):
    """The library is replaced on disk (renamed over, as an update would) after the solve read and hashed it and before
    it is loaded: the solve loads the bytes it hashed (the pinned law, interface version 1), not the replacement (a
    version-2 descriptor, which would be refused), and records their digest."""
    lib = tmp_path / "liblaw.so"
    shutil.copy(plugins["knee"], lib)
    other = tmp_path / "staged.so"
    shutil.copy(plugins["knee_v2"], other)
    pinned = hashlib.sha256(lib.read_bytes()).hexdigest()
    doc = with_plugin(sphere_2d(), "knee", lib)
    doc["materials"]["knee"]["bh"]["sha256"] = pinned
    path = tmp_path / "d.json"
    path.write_text(json.dumps(doc))
    stem = tmp_path / "pause"
    wd, status = tmp_path / "run", tmp_path / "status.json"
    env = dict(os.environ, OMP_NUM_THREADS="1", AXMP_TEST_PLUGIN_LOAD_PAUSE=str(stem))
    p = subprocess.Popen([axmp_exe(), "solve", str(path), "-o", str(wd), "-v", "0", "--status-file", str(status), FLAG],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    read = Path(str(stem) + ".read")
    t0 = time.time()
    while not read.exists() and time.time() - t0 < 120 and p.poll() is None:
        time.sleep(0.02)
    assert read.exists(), (p.poll(), p.communicate()[0][-800:] if p.poll() is not None else "")
    assert read.read_text().strip() == pinned
    os.replace(other, lib)                                   # the file the design names is now another library
    Path(str(stem) + ".go").touch()
    out, err = p.communicate(timeout=600)
    assert p.returncode == 0, (out[-800:], err[-800:])
    res = json.loads((wd / "results.json").read_text())
    (rec,) = res["plugins"]
    assert rec["sha256"] == pinned and rec["abi_version"] == 1, rec
    assert hashlib.sha256(lib.read_bytes()).hexdigest() != pinned   # precondition: the file on disk was replaced


def test_without_a_pin_the_recorded_digest_is_of_the_bytes_loaded(plugins, tmp_path):
    """Without a pin the same swap: the law loaded is the one read, and results.plugins records the digest of those
    bytes, not of the file the path names afterwards."""
    lib = tmp_path / "liblaw.so"
    shutil.copy(plugins["knee"], lib)
    read_digest = hashlib.sha256(lib.read_bytes()).hexdigest()
    other = tmp_path / "staged.so"
    shutil.copy(plugins["knee_v2"], other)
    path = tmp_path / "d.json"
    path.write_text(json.dumps(with_plugin(sphere_2d(), "knee", lib)))
    stem = tmp_path / "pause"
    env = dict(os.environ, OMP_NUM_THREADS="1", AXMP_TEST_PLUGIN_LOAD_PAUSE=str(stem))
    p = subprocess.Popen([axmp_exe(), "solve", str(path), "-o", str(tmp_path / "run"), "-v", "0", FLAG], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    read = Path(str(stem) + ".read")
    t0 = time.time()
    while not read.exists() and time.time() - t0 < 120 and p.poll() is None:
        time.sleep(0.02)
    assert read.exists()
    os.replace(other, lib)
    Path(str(stem) + ".go").touch()
    out, err = p.communicate(timeout=600)
    assert p.returncode == 0, (out[-800:], err[-800:])
    (rec,) = json.loads((tmp_path / "run" / "results.json").read_text())["plugins"]
    assert rec["sha256"] == read_digest and rec["abi_version"] == 1, rec


# --------------------------------------------------------------------------------------- 2. threads after the solve
@pytest.mark.skipif(not OPENMP, reason="a build without OpenMP has no threaded region")
def test_a_law_without_thread_safety_is_evaluated_by_one_thread_after_the_solve(plugins, tmp_path):
    """Solved on one thread, the scene of the same results then made with four: the scene's threaded loop evaluates the
    law on several threads, never two at once (the plug-in's first evaluation on each thread waits up to 200 ms for
    another to start: without the serialization they overlap)."""
    marker = tmp_path / "marker.txt"
    old = os.environ.get("AXMP_TEST_LAW_MARKER")
    os.environ["AXMP_TEST_LAW_MARKER"] = str(marker)
    try:
        axmp.set_threads(1)
        doc = with_plugin(sphere_2d_fine(), "knee", plugins["knee_unsafe"], rendezvous=1)
        res = axmp.Design(doc).solve(workdir=str(tmp_path / "py"), verbose=0, allow_plugins=True)
        axmp.set_threads(4)
        res.scene()
        del res
        gc.collect()
    finally:
        axmp.set_threads(1)
        if old is None:
            os.environ.pop("AXMP_TEST_LAW_MARKER", None)
        else:
            os.environ["AXMP_TEST_LAW_MARKER"] = old
    s = last_stats(read_marker(marker))
    assert s["engine_threads"] >= 2, s            # precondition: the scene evaluated the law on several threads
    assert s["engine_max_concurrent"] == 1, s


# ------------------------------------------------------------------------- 3. solvers that do not load plug-ins
def test_the_cross_section_solver_refuses_a_plugin_law(plugins, tmp_path):
    from axionmultiphysics import cavity_xsec as cx
    d = cx.cylinder_rods_design(0.05, [], wall_rf=cx.skin_rf(5.8e7), modes=2, families=("TM",), h=0.05 / 8, length=0.25)
    doc = json.loads(json.dumps(d.doc))
    doc.setdefault("materials", {})["fe"] = {"kind": "iron", "bh": plugin_bh(plugins["knee"])}
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(doc).solve(workdir=str(tmp_path / "wd"), verbose=0, allow_plugins=True)
    assert e.value.code == "law.plugin_not_allowed" and e.value.where == "/materials/fe/bh", (e.value.code, str(e.value))


def test_the_imported_mesh_full_wave_solver_refuses_a_plugin_law(plugins, tmp_path):
    import test_comsol_import2d as C
    groups = [{"attr": 10001, "name": "lport1", "type": "port"}, {"attr": 10002, "name": "walls", "type": "pec"}]
    d, _, _ = C._plates_design(tmp_path / "m", groups)
    d["materials"] = {"fe": {"kind": "iron", "bh": plugin_bh(plugins["knee"])}}
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(d).solve(workdir=str(tmp_path / "wd"), verbose=0, allow_plugins=True)
    assert e.value.code == "law.plugin_not_allowed" and e.value.where == "/materials/fe/bh", (e.value.code, str(e.value))


# ------------------------------------------------------------------------------- 4. laws failing in one part
@needs_3d
def test_a_tangent_not_finite_at_a_finite_residual_ends_the_3d_solve_with_law_not_finite(plugins, tmp_path):
    """The 400 T sphere with a plug-in whose dH/dB alone is NaN beyond 150 T: the residual is finite, the Newton system
    is not; it is not handed to the Krylov solver (whose check of a finite residual stops the process), and the stage
    ends with law_not_finite, results written and marked, exit 3."""
    N = newton_cases()
    r = solve(with_plugin(sphere_3d(400.0), "fe", plugins["knee"], tangent_nan_from_T=BEYOND_T), tmp_path, "tan3d")
    assert r.code == 3, (r.code, r.proc.stdout[-800:], r.proc.stderr[-800:])
    nl = r.results["static"]["nonlinear"]
    assert nl["converged"] is False and nl["reason"] == "law_not_finite", nl
    N.assert_marked_not_converged(r.results, "law_not_finite")


def test_an_energy_not_finite_ends_the_toroidal_iteration_with_law_not_finite(plugins, tmp_path):
    """The toroidal block (every point beyond 150 T) with a plug-in whose energy alone is NaN beyond 150 T: B(H) and H are
    finite, the passes converge, and the energy correction finds the energy not finite: converged false, law_not_finite,
    the energy that of the last finite pass, exit 3."""
    N = newton_cases()
    r = solve(with_plugin(toroidal_block(), "soft_iron", plugins["knee"], energy_nan_from_T=BEYOND_T), tmp_path, "en")
    assert r.code == 3, (r.code, r.status)
    sv = r.results["static"]["toroidal"]["solver"]
    assert sv["converged"] is False and sv["reason"] == "law_not_finite", sv
    assert all_finite(r.results["static"]["toroidal"]), r.results["static"]["toroidal"]
    N.assert_marked_not_converged(r.results, "law_not_finite")


def test_the_rf_problems_after_a_toroidal_law_not_finite_use_the_initial_permeability(plugins, tmp_path):
    """G0's toroidal design with its pickup and the sheath holding 1000 Wb, with a plug-in NaN beyond 150 T: the static
    toroidal iteration ends with law_not_finite, and the pickup's RF problems take the iron's initial permeability (not
    the law at a state where it is NaN): the coupling and the pickup are finite."""
    d = toroidal_flux()
    pk = g0("iron_toroidal_axi")["pickup"]
    d["pickup"] = pk
    r = solve(with_plugin(d, "soft_iron", plugins["knee"], nan_from_T=BEYOND_T), tmp_path, "rf")
    assert r.code == 3, (r.code, r.status)
    assert r.results["static"]["toroidal"]["solver"]["reason"] == "law_not_finite"
    assert all_finite(r.results["coupling"]), r.results["coupling"]
    assert all_finite({k: v for k, v in r.results["pickup"].items() if k != "status"}), r.results["pickup"]


# ------------------------------------------------------------------- 5. load-time evaluations ask for all parts
def test_the_load_time_evaluations_do_not_depend_on_the_design(plugins, tmp_path):
    """The host's checks ask for all parts and the engines never do, which is how a plug-in tells them apart: the count
    of all-parts evaluations is that of the load alone, the same for two designs whose solves differ."""
    a = solve(with_plugin(sphere_2d(), "knee", plugins["knee"]), tmp_path, "a")
    d2 = sphere_2d()
    d2["background"]["Bz"] = 2.5
    b = solve(with_plugin(d2, "knee", plugins["knee"]), tmp_path, "b")
    assert a.code == 0 and b.code == 0
    sa, sb = last_stats(a.marker()), last_stats(b.marker())
    assert sa["engine_evaluations"] != sb["engine_evaluations"], (sa, sb)       # precondition: the solves differ
    assert sa["evaluations"] - sa["engine_evaluations"] == sb["evaluations"] - sb["engine_evaluations"], (sa, sb)


# ------------------------------------------------------------------------------------------------- 6. MCP
def _mcp(tmp_path, doc, accept: bool):
    pytest.importorskip("mcp")
    import asyncio
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client
    ws = tmp_path / ("ws_a" if accept else "ws")
    (ws / "designs").mkdir(parents=True)
    # a design put into the workspace by other means than the tools
    (ws / "designs" / "placed.json").write_text(json.dumps(dict(doc, name="placed")))
    env = {"AXMP_WORKSPACE": str(ws), "AXMP_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": str(Path(axmp.__file__).resolve().parents[1])}
    for k in ("LD_LIBRARY_PATH", "AXMP_MESHER", "AXMP_EXE", "PATH", "HOME", "AXIONMULTIPHYSICS_DEPS"):
        if k in os.environ:
            env[k] = os.environ[k]
    args = ["-m", "axionmultiphysics.mcp_server"] + (["--accept-plugin-designs"] if accept else [])
    params = StdioServerParameters(command=sys.executable, args=args, env=env)

    async def go():
        async with stdio_client(params, errlog=sys.__stderr__) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                put = json.loads((await s.call_tool("put_design", {"name": "pl", "design": doc})).content[0].text)
                rep = json.loads((await s.call_tool("material_report", {"name": "placed", "material": "knee"}))
                                 .content[0].text)
                return put, rep

    return asyncio.run(asyncio.wait_for(go(), 600))


def test_the_mcp_server_refuses_a_design_that_names_a_plugin(plugins, tmp_path):
    """Started as an MCP client starts it, the server refuses every design that names a plug-in library, written through
    its tools or found in its workspace (law.plugin_not_allowed at the law): a caller cannot choose a library that the
    user's own later solve would run. Started with --accept-plugin-designs (the server's own command line, which no tool
    sets) it stores and reports them, and still never loads one."""
    doc = with_plugin(sphere_2d(), "knee", plugins["knee"])
    put, rep = _mcp(tmp_path, doc, accept=False)
    assert put["ok"] is False and put.get("code") == "law.plugin_not_allowed" and put.get("where") == "/materials/knee/bh", put
    assert rep["ok"] is False and rep.get("code") == "law.plugin_not_allowed", rep
    assert not (tmp_path / "ws" / "designs" / "pl.json").exists()
    put, rep = _mcp(tmp_path, doc, accept=True)
    assert put["ok"] is True and rep["ok"] is True and rep["report"]["status"] == "deferred", (put, rep)


def test_allow_plugins_is_a_bool(plugins, tmp_path):
    doc = with_plugin(sphere_2d(), "knee", plugins["knee"])
    for v in (1, "yes", None):
        with pytest.raises(TypeError):
            axmp.Design(copy.deepcopy(doc)).solve(workdir=str(tmp_path / "py"), verbose=0, allow_plugins=v)


# ------------------------------------------------------------------- 7. the small-signal model of an object law
def test_a_plugin_takes_the_small_signal_model_and_curve_of_an_object_law(plugins, tmp_path):
    """bh.small_signal and bh.curve of a plug-in mean what they mean for every object law: G0's iron_knee_axi with the
    knee plug-in and with the object knee law, both "secant" and "normal", give the same results (but the object knee's
    C0 finding), with the given model reported."""
    doc, mat = g0("iron_knee_axi"), "soft_iron"
    ref = with_object_knee(doc, mat)
    ref["materials"][mat]["bh"].update({"small_signal": {"model": "secant"}, "curve": "normal"})
    pl = with_plugin(doc, mat, plugins["knee"])
    pl["materials"][mat]["bh"].update({"small_signal": {"model": "secant"}, "curve": "normal"})
    a = solve(ref, tmp_path, "object", allow=False)
    b = solve(pl, tmp_path, "plugin")
    assert a.code == 0 and b.code == 0, (a.status, b.status)
    assert b.results["pickup"]["small_signal"][mat]["model"] == "secant", b.results["pickup"]["small_signal"]
    a.results["findings"] = [f for f in a.results.get("findings", []) if f.get("code") != "law.not_smooth"]
    if not a.results["findings"]:
        a.results.pop("findings")
    # the bias threshold of the "normal" curve's warning is 1 % of the saturation polarization: the object knee's closed
    # form, the plug-in's largest B - mu0 H on its sample (equal to a few ulp: measured 4.7e-15 relative)
    diff = [(p, v) for p, v in differences(a.results, b.results)
            if not (p[-1] == "bias_threshold_T" and isinstance(v, tuple) and abs(v[0] - v[1]) <= 1e-13 * abs(v[0]))]
    assert not diff, diff[:5]


# ----------------------------------------------------------- 8. one lock per library, across the materials using it
def _two_material_sphere(lib: Path) -> dict:
    """sphere_2d_fine() with its ball split into an inner ball (radius 70 mm, material "knee2") and the shell around it
    ("knee"), both with the plug-in `lib` (about 700 iron elements each, several chunks of the threaded loops)."""
    d = with_plugin(sphere_2d_fine(), "knee", lib, rendezvous=1)
    ball = d["regions"][0]
    inner = json.loads(json.dumps(ball["shape"]).replace("0.1", "0.07"))
    ball["shape"] = {"difference": [ball["shape"], inner]}
    d["regions"].append({"name": "core", "shape": inner, "material": "knee2", "mesh_size": 0.005, "surface_size": 0.005})
    d["materials"]["knee2"] = copy.deepcopy(d["materials"]["knee"])
    return d


@pytest.mark.skipif(not OPENMP, reason="a build without OpenMP has no threaded region")
def test_two_materials_of_one_library_without_thread_safety_are_never_evaluated_at_once(plugins, tmp_path):
    """Two materials using one plug-in library that is not thread-safe: the library's state is shared by its instances
    (the test plug-in's counters are), so the lock is the library's. Solved on one thread, the scene of the same results
    then made with four evaluates the two laws on several threads, never two evaluations at once, of either material."""
    marker = tmp_path / "marker.txt"
    old = os.environ.get("AXMP_TEST_LAW_MARKER")
    os.environ["AXMP_TEST_LAW_MARKER"] = str(marker)
    try:
        axmp.set_threads(1)
        doc = _two_material_sphere(plugins["knee_unsafe"])
        res = axmp.Design(doc).solve(workdir=str(tmp_path / "py"), verbose=0, allow_plugins=True)
        recs = res.data["plugins"]
        assert len(recs) == 2 and recs[0]["sha256"] == recs[1]["sha256"], recs   # two materials, one library
        axmp.set_threads(4)
        res.scene()
        del res
        gc.collect()
    finally:
        axmp.set_threads(1)
        if old is None:
            os.environ.pop("AXMP_TEST_LAW_MARKER", None)
        else:
            os.environ["AXMP_TEST_LAW_MARKER"] = old
    m = read_marker(marker)
    assert sum(1 for k, _ in m if k == "load") == 1, m                  # one library loaded
    s = last_stats(m)
    assert s["engine_threads"] >= 2, s            # precondition: the scene evaluated the laws on several threads
    assert s["engine_max_concurrent"] == 1, s

# ------------------------------------------------------- 9. the problems about a static state where the law is NaN
def _pickup_and_inductance(r) -> tuple[float, list]:
    ind = r.results["static"].get("inductance", {}).get("incremental_H_per_turn2")
    return r.results["pickup"]["L_p_H"], ind


# the outputs of iron_knee_axi at NI = 1e8 A that evaluate the law at the written state, where it is NaN in the core
# (beyond those of the run at 1e-3 A): its residuals, its energies (the co-energy and the interaction potential of its
# persistent circuit too), the net current of the pickup ring (which touches the core), the forces whose stress takes
# the law (the ring's, and the core's surface form, whose traction at the contact with the ring takes H_t from the law;
# the cluster of the two: the bodies' sum, its residual and the contact_split finding's sum) and the closure check, the
# law's values in the core; the apparent inductance (the state is not the design's)
KNEE_AXI_LAW_NOT_FINITE_NULLS = {
    "/static/nonlinear/relative_residual", "/static/poloidal/solver/final_residual",
    "/static/poloidal/solver/relative_residual", "/checks/1/relative_residual",
    "/static/poloidal/energy_J", "/static/poloidal/energy_quadratic_J", "/coupling/W_mag_J", "/coupling/g_factor",
    "/static/poloidal/bodies/0/net_azimuthal_current_A",
    "/forces/superconductor:pickup_ring/Fz_N", "/forces/closure/bodies/2/Fz_N", "/forces/closure/relative",
    "/forces/closure/sum_Fz_N", "/checks/4/relative", "/checks/4/sum_Fz_N",
    "/static/nonlinear/regions/core/H_max_A_m", "/static/nonlinear/regions/core/saturated_fraction",
    "/static/nonlinear/regions/core/mu_r_secant_min", "/static/nonlinear/regions/core/mu_r_secant_max",
    "/static/nonlinear/regions/core/mu_r_differential_min", "/static/nonlinear/regions/core/mu_r_differential_max",
    "/static/inductance/apparent_H_per_turn2",
    "/static/poloidal/coenergy_J", "/static/poloidal/interaction_potential_J",
    "/forces/iron:core/Fz_N", "/forces/closure/bodies/3/Fz_N", "/forces/distributions/core/Fr_N",
    "/forces/distributions/core/Fz_N", "/forces/clusters/0/bodies_Fz_sum_N", "/forces/clusters/0/residual_Fz_N",
    "/forces/clusters/0/residual_relative", "/findings/3/details/bodies_Fz_sum_N",
}


def contact_sample_nulls(results: dict) -> set:
    """The samples of the core's surface traction on its face against the pickup ring (r = Rc = 0.1 m, |z| < 0.05 m),
    where the traction takes H_t from the law: null at the law_not_finite state (40 samples on G0's mesh)."""
    d = results["forces"]["distributions"]["core"]
    idx = [i for i, (r, z) in enumerate(zip(d["r_m"], d["z_m"])) if abs(r - 0.1) < 1e-9 and abs(z) < 0.05]
    assert len(idx) == 40, idx
    return {f"/forces/distributions/core/{k}/{i}" for k in ("traction_r_Pa", "traction_z_Pa", "f_r_N_per_m",
                                                             "f_z_N_per_m") for i in idx}


def test_the_pickup_and_inductances_after_a_poloidal_law_not_finite_use_the_initial_permeability(plugins, tmp_path):
    """G0's iron_knee_axi driven at NI = 1e8 A from the linear initial guess, with the knee plug-in NaN beyond 150 T: the
    poloidal Newton solve ends with law_not_finite at a state where the law is NaN in the core. The pickup's RF problems
    and the windings' incremental inductances take the iron's initial permeability there (not the law at that state):
    the results are written, finite but for the nulls of law_not_finite, and L_p and the inductance are those of the
    same design at NI = 1e-3 A (static |B| at most 2.4e-8 T, below the knee: the law's tangent is its initial slope)."""
    N = newton_cases()
    base = with_solver(g0("iron_knee_axi"), initial_guess="linear")
    runs = {}
    for name, NI in (("low", 1e-3), ("high", 1e8)):
        d = copy.deepcopy(base)
        d["parameters"]["NI"] = NI
        runs[name] = solve(with_plugin(d, "soft_iron", plugins["knee"], nan_from_T=BEYOND_T), tmp_path, name)
    lo, hi = runs["low"], runs["high"]
    assert lo.code == 0, (lo.code, lo.status, lo.proc.stderr[-800:])
    assert hi.code == 3 and hi.results is not None, (hi.code, hi.status, hi.proc.stderr[-800:])
    nl = hi.results["static"]["nonlinear"]
    assert nl["converged"] is False and nl["reason"] == "law_not_finite", nl
    N.assert_marked_not_converged(hi.results, "law_not_finite")
    core = nl["regions"]["core"]
    assert core["B_max_T"] > BEYOND_T and core["law_not_finite_points"] > 0, core   # the law is NaN there
    assert core["mu_r_differential_min"] is None and core["H_max_A_m"] is None, core
    # the outputs that evaluate the law at that state are null, exactly those: the pickup's and the inductance's are not
    extra = null_paths(hi.results) - null_paths(lo.results)
    assert extra == KNEE_AXI_LAW_NOT_FINITE_NULLS | contact_sample_nulls(hi.results), sorted(extra)
    assert all_finite({k: v for k, v in hi.results["pickup"].items() if k != "status"}), hi.results["pickup"]
    (Lp_lo, ind_lo), (Lp_hi, ind_hi) = _pickup_and_inductance(lo), _pickup_and_inductance(hi)
    assert all_finite(ind_hi) and len(ind_hi) == 1, hi.results["static"].get("inductance")
    assert abs(Lp_hi - Lp_lo) <= 1e-8 * abs(Lp_lo), (Lp_hi, Lp_lo)
    assert abs(ind_hi[0][0] - ind_lo[0][0]) <= 1e-8 * abs(ind_lo[0][0]), (ind_hi, ind_lo)


@needs_3d
def test_the_3d_pickup_after_a_law_not_finite_uses_the_initial_permeability(plugins, tmp_path):
    """The 3D knee core with its winding at 1e8 ampere-turns and the knee plug-in NaN beyond 150 T: law_not_finite at a
    state where the law is NaN; the pickup and the winding's incremental inductance take the iron's initial permeability,
    so the pickup's outputs (L_p_data_uncertainty_H among them) are finite, and L_p and the inductance are those of the
    same design at 1e-3 ampere-turns (static |B| at most 1.8e-8 T, below the knee)."""
    c = json.loads((Path(__file__).resolve().parent / "data" / "background_nonlinear_3d" / "cases.json").read_text())
    base = c["cases"]["core_knee_winding"]["design"]
    runs = {}
    for name, NI in (("low3d", 1e-3), ("high3d", 1e8)):
        d = copy.deepcopy(base)
        d["windings"][0]["ampere_turns"] = NI
        runs[name] = solve(with_plugin(d, "fe", plugins["knee"], nan_from_T=BEYOND_T), tmp_path, name)
    lo, hi = runs["low3d"], runs["high3d"]
    assert lo.code == 0, (lo.code, lo.status, lo.proc.stderr[-800:])
    assert hi.code == 3 and hi.results is not None, (hi.code, hi.status, hi.proc.stderr[-800:])
    assert hi.results["static"]["nonlinear"]["reason"] == "law_not_finite", hi.results["static"]["nonlinear"]
    assert all_finite({k: v for k, v in hi.results["pickup"].items() if k != "status"}), hi.results["pickup"]
    cp = hi.results["coupling"]
    assert cp["W_mag_J"] is None and cp["g_factor"] is None, cp
    (Lp_lo, ind_lo), (Lp_hi, ind_hi) = _pickup_and_inductance(lo), _pickup_and_inductance(hi)
    assert abs(Lp_hi - Lp_lo) <= 1e-6 * abs(Lp_lo), (Lp_hi, Lp_lo)
    assert all_finite(ind_hi) and len(ind_hi) == 1 and ind_lo[0][0] > 0, (ind_hi, ind_lo)
    assert abs(ind_hi[0][0] - ind_lo[0][0]) <= 1e-6 * abs(ind_lo[0][0]), (ind_hi, ind_lo)

