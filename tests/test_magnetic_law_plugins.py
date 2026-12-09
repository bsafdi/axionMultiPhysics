"""Magnetic-law plug-ins (cpp/include/axionmultiphysics/magnetic_law_plugin.h): the grammar, loading only at solve behind
an explicit flag, the solves with a plug-in law, the refusals, threads, non-finite laws, and the static engines through
the same path for built-in and plug-in laws.

The plug-ins are the test plug-ins of cpp/tests/plugins (one C source, one library per line of variants.txt), compiled
here with the system C compiler into a temporary directory, so that these tests need no CMake target. They are not laws
to use: the knee plug-in is the built-in knee law's arithmetic, operation for operation, and its other parameters plant
defects (see the header of test_law_plugin.c). With AXMP_TEST_LAW_MARKER naming a file, a test plug-in appends a line
when it is loaded, created and destroyed: the independent observation of "nothing was loaded".

References, independent of the code under test:
- the built-in knee law (a solve with the knee plug-in must give the bits of a solve with the built-in law: one thread,
  the same mesh; the comparison leaves out only timings, file paths and the new provenance key);
- the closed form of a saturated sphere in a uniform field (B inside = B0 + 2 Js / 3 for B0 well above saturation), and
  the toroidal field of a winding, H = NI / (2 pi r), which put every point of the iron beyond a stated field: so a law
  that is not finite there must end the solve with law_not_finite, and a law whose energy does not integrate its H there
  must end it with line_search_collapsed and a failing directional check;
- the plug-in's own counters (loads, creates, destroys, the most evaluations in progress at once on several threads).

What "beyond the sample" means: a plug-in is checked at load on |B| from 1e-6 T to 100 T (and 0); the planted defects at
150 T and above are invisible to that check by construction, as a defect of a real plug-in outside its checked range is.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

import axionmultiphysics as axmp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))   # the closed-form module the background cases import
sys.path.insert(0, str(ROOT / "tests"))
PLUGIN_DIR = ROOT / "cpp" / "tests" / "plugins"
HEADER = ROOT / "cpp" / "include" / "axionmultiphysics" / "magnetic_law_plugin.h"
MU0 = 1.25663706212e-6
SLOW = bool(os.environ.get("AXMP_SLOW"))
MPI = bool(os.environ.get("AXMP_MPI"))
ENGINE_3D = bool(axmp.build_info().get("engine_3d"))
OPENMP = bool(axmp.build_info().get("openmp"))
needs_3d = pytest.mark.skipif(not ENGINE_3D, reason="needs the 3D engine (MPI build)")
needs_mpi = pytest.mark.skipif(not MPI, reason="starts several MPI ranks; set AXMP_MPI=1")

# The load-time sample ends at 100 T; the planted defects of the solve tests start at 150 T (beyond it, by construction).
BEYOND_T = 150.0
FLAG = "--allow-plugins"
TIMEOUT = 900


# ------------------------------------------------------------------------------------------------ the plug-ins
def _variants() -> dict[str, list[str]]:
    out = {}
    for line in (PLUGIN_DIR / "variants.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, *defs = line.split()
            out[name] = defs
    return out


@pytest.fixture(scope="session")
def plugins(tmp_path_factory) -> dict[str, Path]:
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("needs a C compiler to build the test plug-ins")
    out = tmp_path_factory.mktemp("law_plugins")
    libs = {}
    for name, defs in _variants().items():
        lib = out / f"libaxmp_test_law_{name}.so"
        cmd = [cc, "-std=c11", "-O2", "-fPIC", "-shared", "-ffp-contract=off", "-fvisibility=hidden",
               f"-I{ROOT / 'cpp' / 'include'}", *defs, "-o", str(lib), str(PLUGIN_DIR / "test_law_plugin.c"), "-lm"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == 0, (name, p.stderr[-2000:])
        libs[name] = lib
    return libs


def plugin_bh(lib: Path, **params) -> dict:
    return {"law": "plugin", "library": str(lib), "parameters": dict(params)}


def with_plugin(doc: dict, material: str, lib: Path, keep_mu_r: bool = True, **params) -> dict:
    """`doc` with the material's legacy knee law replaced by the plug-in (its mu_r and B_sat as the plug-in's
    parameters unless given), keeping the material-level mu_r (checked against the law and replaced by it)."""
    d = copy.deepcopy(doc)
    old = d["materials"][material]
    assert old.get("bh") == "knee", old
    p = {"mu_r": float(old["mu_r"]), "B_sat_T": float(old["B_sat"])}
    p.update(params)
    new = {"kind": "iron", "bh": plugin_bh(lib, **p)}
    if keep_mu_r:
        new["mu_r"] = old["mu_r"]
    d["materials"][material] = new
    return d


def with_object_knee(doc: dict, material: str) -> dict:
    """`doc` with the material's legacy knee law replaced by the object knee law of the same parameters (the legacy
    knee's arithmetic; an object law, so its pickup problems take the small-signal model of object laws)."""
    d = copy.deepcopy(doc)
    old = d["materials"][material]
    assert old.get("bh") == "knee", old
    d["materials"][material] = {"kind": "iron", "mu_r": old["mu_r"],
                                "bh": {"law": "knee", "mu_r": float(old["mu_r"]), "B_sat_T": float(old["B_sat"]),
                                       "allow_c0": True}}
    return d


def with_solver(doc: dict, **static) -> dict:
    d = copy.deepcopy(doc)
    d["solver"] = {"static": dict(static)}
    return d


# --------------------------------------------------------------------------------------------------- designs
def g0(name: str) -> dict:
    return json.loads((ROOT / "tests" / "g0" / "designs" / f"{name}.json").read_text())


def sphere_2d(B0: float = 1.0) -> dict:
    """A solid knee-law sphere (mu_r 1000, B_sat 2 T, radius 0.1 m) in a uniform background (material "knee")."""
    import _axi_background_cases as AC
    d = AC.sphere_design("knee", B0, 0.02)
    d["materials"] = {"knee": d["materials"]["knee"]}
    return d


def sphere_3d(B0: float = 1.0) -> dict:
    c = json.loads((ROOT / "tests" / "data" / "background_nonlinear_3d" / "cases.json").read_text())["cases"]
    d = copy.deepcopy(c["sphere_knee_1_coarse"]["design"])
    d["background"]["Bz"] = float(B0)
    return d


def toroidal_block() -> dict:
    """G0's knee block in the static toroidal field of its poloidal winding, without the sheath: H = NI / (2 pi r) in the
    block (0.22 < r < 0.45 m), fixed by the winding; NI = 1e9 A puts every point of the block beyond 350 T (one pass)."""
    d = g0("iron_toroidal_axi")
    d["name"] = "toroidal_block"
    d["regions"] = [r for r in d["regions"] if r["name"] != "sheath"]
    d.pop("superconductors")
    d.pop("pickup")
    d["parameters"]["NI"] = 1e9
    return d


def toroidal_flux() -> dict:
    """G0's toroidal design with the sheath holding 1000 Wb: the iron's field depends on its permeability through the
    flux-constrained hole (several secant passes); every point of the block is beyond 6000 T."""
    d = g0("iron_toroidal_axi")
    d["name"] = "toroidal_flux"
    d["superconductors"][0]["poloidal"]["flux"] = 1000.0
    d.pop("pickup")
    return d


BLOCK_POINTS = ([0.225, 0.3, 0.4, 0.445, 0.3], [0.0, 0.07, -0.07, 0.0, -0.075])   # inside the block (r, z)
BALL_POINTS = ([1e-6, 0.03, 0.06, 0.09, 1e-6, 1e-6, 0.05], [0.0, 0.0, 0.0, 0.0, 0.05, 0.09, 0.08])


# --------------------------------------------------------------------------------------------- the command line
def axmp_exe() -> str:
    from axionmultiphysics._paths import axmp_path
    exe = axmp_path()
    assert exe, "the axmp executable is needed (AXMP_EXE or a build)"
    return str(exe)


def run_cli(args: list, env: dict | None = None, threads: int = 1, cwd: Path | None = None,
            prefix: list | None = None) -> subprocess.CompletedProcess:
    e = dict(os.environ)
    e["OMP_NUM_THREADS"] = str(threads)
    e.update(env or {})
    return subprocess.run((prefix or []) + [axmp_exe()] + [str(a) for a in args], capture_output=True, text=True,
                          env=e, cwd=str(cwd) if cwd else None, timeout=TIMEOUT)


class Run:
    def __init__(self, proc, wd: Path, status: dict | None, marker: Path):
        self.proc, self.wd, self.status, self.marker_path = proc, wd, status, marker
        rp = wd / "results.json"
        self.results = json.loads(rp.read_text()) if rp.exists() else None

    @property
    def code(self) -> int:
        return self.proc.returncode

    def marker(self) -> list[tuple[str, dict]]:
        return read_marker(self.marker_path)

    def meshed(self) -> bool:
        return any((self.wd / f).exists() for f in ("mesh.msh", "mesh3d.msh"))


def solve(doc: dict, tmp: Path, name: str, allow: bool = True, threads: int = 1, extra: tuple = (),
          env: dict | None = None, prefix: list | None = None) -> Run:
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / f"{name}.json"
    path.write_text(json.dumps(doc, indent=1))
    wd, status, marker = tmp / f"run_{name}", tmp / f"status_{name}.json", tmp / f"marker_{name}.txt"
    for f in (status, marker):
        f.unlink(missing_ok=True)
    args = ["solve", path, "-o", wd, "-v", "0", "--status-file", status, *extra] + ([FLAG] if allow else [])
    e = {"AXMP_TEST_LAW_MARKER": str(marker)}
    e.update(env or {})
    p = run_cli(args, env=e, threads=threads, prefix=prefix)
    st = json.loads(status.read_text()) if status.exists() else None
    return Run(p, wd, st, marker)


def read_marker(path: Path) -> list[tuple[str, dict]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        kv = {k: int(v) for k, v in (t.split("=") for t in parts if "=" in t)}
        out.append((parts[0], kv))
    return out


def kinds(marker: list) -> list[str]:
    return [k for k, _ in marker]


def last_stats(marker: list) -> dict:
    d = [kv for k, kv in marker if k == "destroy"]
    assert d, marker
    return d[-1]


def assert_refused(run: Run, code: str, where: str | None = None, check: str | None = None) -> dict:
    """The command line refused the solve with `code` (exit 1), before meshing; returns the details."""
    assert run.code == 1, (run.code, run.proc.stdout[-800:], run.proc.stderr[-800:])
    st = run.status
    assert st is not None and st.get("ok") is False, st
    assert st.get("code") == code, st
    if where is not None:
        assert st.get("where") == where, st
    det = st.get("details") or {}
    if check is not None:
        assert det.get("check") == check, st
    assert not run.meshed(), "refused before meshing"
    assert run.results is None
    return det


# ------------------------------------------------------------------------------------------------ comparison
def _same_number(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    return struct.pack("<d", float(a)) == struct.pack("<d", float(b))


def differences(a, b, path=(), out=None, numbers_only=False) -> list:
    """Every difference of two results (or scenes) but timings (keys ending in 'seconds' or '_s', the top-level
    'timing'), the mesher's file paths (mesh.info.settings) and the provenance key 'plugins'. Numbers bit for bit."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = path + (k,)
            if (not path and k in ("timing", "plugins")) or str(k).endswith("seconds") or str(k).endswith("_s") or \
                    p == ("mesh", "info", "settings"):
                continue
            if k not in a or k not in b:
                out.append((p, "only in one"))
            else:
                differences(a[k], b[k], p, out, numbers_only)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f"lengths {len(a)} {len(b)}"))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                differences(x, y, path + (i,), out, numbers_only)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not _same_number(a, b):
            out.append((path, (a, b)))
    elif not numbers_only and a != b:
        out.append((path, (a, b)))
    return out


def all_finite(x) -> bool:
    """Every number finite, and no null: the results write a NaN or an infinity as JSON null."""
    if x is None:
        return False
    if isinstance(x, dict):
        return all(all_finite(v) for v in x.values())
    if isinstance(x, list):
        return all(all_finite(v) for v in x)
    if isinstance(x, float):
        return math.isfinite(x)
    return True


def null_paths(x, path="") -> set:
    """The JSON pointers of every null (or non-finite number) in x."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return {path}
    out = set()
    if isinstance(x, dict):
        for k, v in x.items():
            out |= null_paths(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out |= null_paths(v, f"{path}/{i}")
    return out


# The outputs that evaluate the law at the written state of a law_not_finite solve, where the law is not finite at some
# points (here every point of the ball: the drive's first iterate is already beyond its finite range): null, as
# documented (docs/design_format.md, static.nonlinear.reason). Everything else is finite.
LAW_NOT_FINITE_NULLS_2D = {
    "/static/poloidal/energy_quadratic_J", "/static/poloidal/reaction_secant_form_J",
    "/static/poloidal/interaction_potential_J",   # w(B_tot) of the law at that state
    "/static/poloidal/solver/final_residual", "/static/poloidal/solver/relative_residual",
    "/static/nonlinear/relative_residual", "/checks/0/relative_residual",
    # the law's values in the region where it is not finite (at every point of the ball)
    "/static/nonlinear/regions/ball/H_max_A_m", "/static/nonlinear/regions/ball/saturated_fraction",
    "/static/nonlinear/regions/ball/mu_r_secant_min", "/static/nonlinear/regions/ball/mu_r_secant_max",
    "/static/nonlinear/regions/ball/mu_r_differential_min", "/static/nonlinear/regions/ball/mu_r_differential_max",
}
LAW_NOT_FINITE_NULLS_3D = {
    "/static/reaction_secant_form_J", "/static/nonlinear/relative_residual",
    "/static/interaction_potential_J",   # w(B_tot) of the law at that state
    # no Newton step was accepted (the stage ended at its first iterate): null without a step, as always
    "/static/nonlinear/last_step_field_change",
    "/static/nonlinear/gauge/estimated_relative_bias", "/static/nonlinear/gauge/region",
    "/static/nonlinear/regions/ball/H_max_A_m", "/static/nonlinear/regions/ball/saturated_fraction",
    "/static/nonlinear/regions/ball/mu_r_secant_min", "/static/nonlinear/regions/ball/mu_r_secant_max",
    "/static/nonlinear/regions/ball/mu_r_differential_min", "/static/nonlinear/regions/ball/mu_r_differential_max",
}


def newton_cases():
    import _newton_cases as N   # the helpers of the static Newton tests (marks, reasons)
    return N


# =============================================================================== 1. grammar; nothing loads but a solve
def test_a_plugin_document_validates_and_resolves_without_loading(plugins, tmp_path):
    """validate and resolve accept a plug-in law, report it as deferred, and load nothing (the plug-in's marker stays
    empty), also when the library does not exist; Design(...) and Design.validate() likewise."""
    marker = tmp_path / "marker.txt"
    env = {"AXMP_TEST_LAW_MARKER": str(marker)}
    for lib in (plugins["knee"], tmp_path / "no_such_library.so"):
        doc = with_plugin(sphere_2d(), "knee", lib)
        path = tmp_path / "d.json"
        path.write_text(json.dumps(doc))
        p = run_cli(["validate", path], env=env)
        assert p.returncode == 0, p.stdout[-800:]
        out = json.loads(p.stdout)
        deferred = [f for f in out.get("findings", []) if f.get("kind") == "deferred"]
        assert [(f["code"], f["where"]) for f in deferred] == [("law.plugin_refused", "/materials/knee/bh")], out
        p = run_cli(["resolve", path], env=env)
        assert p.returncode == 0, p.stdout[-800:]
        bh = json.loads(p.stdout)["materials"]["knee"]["bh"]
        assert bh["law"] == "plugin" and bh["status"] == "deferred", bh
        assert bh["library"] == str(lib) and bh["parameters"] == {"mu_r": 1000.0, "B_sat_T": 2.0}, bh
        old = os.environ.get("AXMP_TEST_LAW_MARKER")
        os.environ["AXMP_TEST_LAW_MARKER"] = str(marker)
        try:
            v = axmp.Design(copy.deepcopy(doc)).validate()
        finally:
            if old is None:
                os.environ.pop("AXMP_TEST_LAW_MARKER")
            else:
                os.environ["AXMP_TEST_LAW_MARKER"] = old
        assert v["ok"] is True, v
    assert read_marker(marker) == [], read_marker(marker)


def test_mesh_and_the_material_report_do_not_load(plugins, tmp_path):
    """axmp mesh meshes a plug-in design without loading it; axmp material reports the law as deferred."""
    marker = tmp_path / "marker.txt"
    env = {"AXMP_TEST_LAW_MARKER": str(marker)}
    doc = with_plugin(sphere_2d(), "knee", plugins["knee"])
    path = tmp_path / "d.json"
    path.write_text(json.dumps(doc))
    p = run_cli(["mesh", path, "-o", tmp_path / "m"], env=env)
    assert p.returncode == 0, p.stdout[-800:] + p.stderr[-800:]
    assert (tmp_path / "m" / "mesh.msh").exists()
    p = run_cli(["material", path, "knee", "--json"], env=env)
    assert p.returncode == 0, p.stdout[-800:] + p.stderr[-800:]
    rep = json.loads(p.stdout)
    assert rep["law"] == "plugin" and rep["status"] == "deferred" and rep["library"] == str(plugins["knee"]), rep
    assert read_marker(marker) == []


BASE_BH = {"law": "plugin", "library": "/x/liblaw.so", "parameters": {"mu_r": 1000}}


def _doc_with_bh(bh, **material) -> dict:
    d = sphere_2d()
    m = {"kind": "iron", "bh": bh}
    m.update(material)
    d["materials"]["knee"] = m
    return d


P = "/materials/knee"


@pytest.mark.parametrize("bh, material, code, where, words", [
    ({"law": "plugin"}, {}, "", f"{P}/bh", "library"),
    ({**BASE_BH, "library": 3}, {}, "", f"{P}/bh/library", "string"),
    ({**BASE_BH, "library": ""}, {}, "", f"{P}/bh/library", "empty"),
    ({**BASE_BH, "parameters": [1, 2]}, {}, "", f"{P}/bh/parameters", "object"),
    ({**BASE_BH, "frobnicate": 1}, {}, "", f"{P}/bh", "frobnicate"),
    ({**BASE_BH, "sha256": "abc"}, {}, "", f"{P}/bh/sha256", "64"),
    (BASE_BH, {"B_sat": 1.5}, "law.not_applicable", f"{P}/B_sat", "B_sat"),
], ids=["no_library", "library_not_a_string", "empty_library", "parameters_not_an_object", "unknown_key",
        "malformed_sha256", "B_sat_beside"])
def test_grammar_refusals(bh, material, code, where, words):
    """Grammar errors at parse (validate, Design(...)), at the user's pointer: the parser's generic messages for a missing
    key, a wrong type, an unknown key (whose hint lists the plug-in object's keys), an empty library path and a SHA-256
    that is not 64 hexadecimal digits (as for T_K <= 0 of a table); law.not_applicable for a legacy key beside it."""
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(_doc_with_bh(bh, **material)).validate()
    err = e.value
    assert words in str(err) and err.where == where and err.code == code, (err.code, err.where, str(err))
    if words == "frobnicate":
        assert all(k in err.hint for k in ("library", "parameters", "sha256", "source")), err.hint


def test_a_plugin_law_on_a_material_that_is_not_iron():
    """The rule of every object law: an object `bh` on a material that is not iron (already in force before plug-ins;
    kept as a guard that the plug-in kind follows it)."""
    d = sphere_2d()
    d["materials"]["knee"] = {"kind": "linear", "mu_r": 5.0, "bh": dict(BASE_BH)}
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(d).validate()
    assert e.value.code == "law.not_applicable" and e.value.where == "/materials/knee/bh", (e.value.code, str(e.value))


def test_unknown_kind_lists_plugin():
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(_doc_with_bh({"law": "no_such_law"})).validate()
    assert e.value.code == "law.unknown_kind" and "plugin" in (e.value.details or {}).get("valid", []), e.value.details


def test_schema_accepts_the_plugin_object():
    jsonschema = pytest.importorskip("jsonschema")
    from axionmultiphysics import _core
    schema = json.loads(_core.schema())
    jsonschema.validate(_doc_with_bh(dict(BASE_BH, sha256="0" * 64, source="s")), schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(_doc_with_bh(dict(BASE_BH, frobnicate=1)), schema)


def test_a_solve_without_the_flag_is_refused_before_loading_or_meshing(plugins, tmp_path):
    """axmp solve without --allow-plugins: law.plugin_not_allowed where the law is named, before anything is loaded or
    meshed; no environment variable enables plug-ins; Design.solve() without allow_plugins likewise."""
    doc = with_plugin(sphere_2d(), "knee", plugins["knee"])
    r = solve(doc, tmp_path, "noflag", allow=False)
    assert_refused(r, "law.plugin_not_allowed", "/materials/knee/bh")
    assert r.marker() == []
    hint = r.status.get("hint", "") + r.status.get("error", "")
    assert FLAG in hint and "allow_plugins" in hint, r.status
    env = {k: "1" for k in ("AXMP_ALLOW_PLUGINS", "AXMP_PLUGINS", "AXMP_ENABLE_PLUGINS", "ALLOW_PLUGINS")}
    r = solve(doc, tmp_path, "noflag_env", allow=False, env=env)
    assert_refused(r, "law.plugin_not_allowed", "/materials/knee/bh")
    assert r.marker() == []
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(copy.deepcopy(doc)).solve(workdir=str(tmp_path / "py"), verbose=0)
    assert e.value.code == "law.plugin_not_allowed", (e.value.code, str(e.value))


def test_design_solve_with_allow_plugins(plugins, tmp_path):
    """Design.solve(allow_plugins=True) solves in the process (the knee plug-in) and records the plug-in."""
    doc = with_plugin(sphere_2d(), "knee", plugins["knee"])
    res = axmp.Design(doc).solve(workdir=str(tmp_path / "py"), verbose=0, allow_plugins=True)
    assert res.data["static"]["nonlinear"]["converged"] is True
    assert [p["material"] for p in res.data["plugins"]] == ["knee"], res.data.get("plugins")


def test_the_usage_text_names_the_flag():
    p = subprocess.run([axmp_exe()], capture_output=True, text=True)
    line = [ln for ln in (p.stdout + p.stderr).splitlines() if "axmp solve" in ln]
    assert line and FLAG in line[0], line


def test_mcp_sources_never_enable_plugins():
    """The MCP server and its worker never pass the flag: plug-ins never load through the MCP server."""
    for f in ("mcp_server.py", "_mcp_worker.py"):
        text = (ROOT / "python" / "axionmultiphysics" / f).read_text()
        assert "allow_plugins=True" not in text and FLAG not in text, f
        assert not re.search(r"allow_plugins\s*=\s*(?!False)", text), f


def test_mcp_never_loads_a_plugin(plugins, tmp_path):
    """Through the MCP server: put_design validates the design (nothing loads), solve_design is refused with
    law.plugin_not_allowed, material_report says deferred; the plug-in's marker stays empty."""
    pytest.importorskip("mcp")
    import asyncio
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client
    ws = tmp_path / "ws"
    (ws / "designs").mkdir(parents=True)
    marker = tmp_path / "marker.txt"
    env = {"AXMP_WORKSPACE": str(ws), "AXMP_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": str(Path(axmp.__file__).resolve().parents[1]), "AXMP_TEST_LAW_MARKER": str(marker)}
    for k in ("LD_LIBRARY_PATH", "AXMP_MESHER", "AXMP_EXE", "PATH", "HOME", "AXIONMULTIPHYSICS_DEPS"):
        if k in os.environ:
            env[k] = os.environ[k]
    doc = with_plugin(sphere_2d(), "knee", plugins["knee"])
    # a server that accepts designs naming a plug-in (its own command-line option): it stores and reports them, and still
    # never loads one; tests/test_magnetic_law_plugin_guards.py checks the default, which refuses them
    params = StdioServerParameters(command=sys.executable,
                                   args=["-m", "axionmultiphysics.mcp_server", "--accept-plugin-designs"], env=env)

    async def go():
        async with stdio_client(params, errlog=sys.__stderr__) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                put = json.loads((await s.call_tool("put_design", {"name": "pl", "design": doc})).content[0].text)
                sol = json.loads((await s.call_tool("solve_design", {"name": "pl", "scene": False})).content[0].text)
                rep = json.loads((await s.call_tool("material_report", {"name": "pl", "material": "knee"}))
                                 .content[0].text)
                return put, sol, rep

    put, sol, rep = asyncio.run(asyncio.wait_for(go(), 600))
    assert put["ok"] is True, put
    assert sol["ok"] is False and sol.get("code") == "law.plugin_not_allowed", sol
    assert rep["ok"] is True and rep["report"]["status"] == "deferred", rep
    assert read_marker(marker) == [], read_marker(marker)


def test_the_header_ships_with_the_package():
    """Plug-in authors compile against the header of the installed package: axionmultiphysics.plugin_include_dir()."""
    d = Path(axmp.plugin_include_dir())
    assert (d / "axionmultiphysics" / "magnetic_law_plugin.h").read_bytes() == HEADER.read_bytes()


def test_the_code_rows():
    from axionmultiphysics import _core
    rows = {r["code"]: r for r in json.loads(_core.error_codes())}
    for code in ("law.plugin_refused", "law.plugin_not_allowed"):
        assert code in rows, code
        assert rows[code]["kinds"] == ["error"] and "em" in rows[code]["paths"] and rows[code]["status"] == "raised", \
            rows[code]


# ================================================================ 2. solves: the knee plug-in is the built-in knee law
CASES_2D = {"sphere_background": lambda: (sphere_2d(), "knee"),
            "iron_knee_axi": lambda: (g0("iron_knee_axi"), "soft_iron"),
            "iron_toroidal_axi": lambda: (g0("iron_toroidal_axi"), "soft_iron")}


@pytest.mark.parametrize("case, variant", [("sphere_background", "knee"), ("sphere_background", "knee_scalar_only"),
                                           ("iron_knee_axi", "knee"), ("iron_toroidal_axi", "knee")])
def test_a_knee_plugin_solve_is_bit_identical_to_the_built_in_law(plugins, tmp_path, case, variant):
    """One thread, the same mesh: results.json and scene.json of the plug-in solve equal those of the built-in knee law
    bit for bit (every number, every warning) but for timings, the mesher's paths and the 'plugins' record. The cases
    reach the background branch of the 2D kernels, the pickup and its RF problems at the static field, forces, the
    peak fields, the static toroidal field's secant iteration (B_of_H) and its flux-constrained hole. Precondition: the
    built-in law's mu_r is the plug-in law's 1/(mu0 nu0) exactly (so Material::mu_r is one number).

    A plug-in is an object law, so its pickup problems take the small-signal model of object laws (differential by
    default); the built-in reference is therefore the object form of the knee law ({"law": "knee", ...}, the legacy
    knee's arithmetic, allow_c0), not the legacy string "knee", whose pickup problems take the secant (measured on
    iron_knee_axi: L_p 1.9427e-7 H differential, 3.7307e-7 H secant). The object knee carries the parse-time finding
    law.not_smooth (a C0 law) that a plug-in does not: that finding (and its line of warnings) alone is left out."""
    doc, mat = CASES_2D[case]()
    mur = float(doc["materials"][mat]["mu_r"])
    assert 1.0 / (MU0 * (1.0 / (MU0 * mur))) == mur      # precondition (exact for 500, 1000, 2000 with this mu0)
    ref = solve(with_object_knee(doc, mat), tmp_path, "builtin", allow=False, extra=("--scene",))
    assert ref.code == 0, ref.proc.stdout[-800:]
    pl = solve(with_plugin(doc, mat, plugins[variant]), tmp_path, "plugin", extra=("--scene",))
    assert pl.code == 0, (pl.proc.stdout[-800:], pl.status)
    smooth = [f for f in ref.results.get("findings", []) if f.get("code") == "law.not_smooth"]
    assert len(smooth) == 1, ref.results.get("findings")
    ref.results["findings"] = [f for f in ref.results["findings"] if f.get("code") != "law.not_smooth"]
    if not ref.results["findings"]:
        ref.results.pop("findings")
    # with a background each finding is also a line of warnings
    ref.results["warnings"] = [w for w in ref.results.get("warnings", []) if not w.startswith("law.not_smooth:")]
    diff = differences(ref.results, pl.results)
    assert not diff, diff[:10]
    # The scene echoes the input design (key "design"), which differs by construction (a string law against the plug-in
    # object). M_over_Msat divides by the law's saturation polarization, which a plug-in does not declare: the host takes
    # the largest J = B - mu0 H on its load-time sample, the knee's closed form B_sat (1 - 1/mu_r) to a few ulp (measured
    # relative 2.3e-15 to 7e-15 on these designs, in the double-precision ranges; the float32 values are equal).
    sa, sb = json.loads((ref.wd / "scene.json").read_text()), json.loads((pl.wd / "scene.json").read_text())
    sa.pop("design", None)
    sb.pop("design", None)
    sdiff = [(p, v) for p, v in differences(sa, sb)
             if not (len(p) >= 3 and p[-2] == "M_over_Msat" and p[-3] == "ranges" and isinstance(v, tuple)
                     and abs(v[0] - v[1]) <= 1e-13 * max(abs(v[0]), abs(v[1])))]
    assert not sdiff, sdiff[:10]
    assert "plugins" not in ref.results and len(pl.results["plugins"]) == 1
    m = pl.marker()
    assert kinds(m) == ["load", "create", "destroy", "unload"], m
    s = last_stats(m)
    assert s["context_size_errors"] == 0 and s["point_size_errors"] == 0 and s["hslot_calls"] == 0, s
    assert s["engine_evaluations"] > 0, s     # the engine evaluated the plug-in (not a cached copy of the law)


def test_the_results_record_the_plugin(plugins, tmp_path):
    """results.plugins: the material, the absolute library path, its SHA-256 (the file's), the law's name and version,
    the interface version, the declarations, the parameters and the checks with their measured defects."""
    lib = plugins["knee"]
    r = solve(with_plugin(sphere_2d(), "knee", lib), tmp_path, "rec")
    assert r.code == 0, r.status
    (p,) = r.results["plugins"]
    assert p["material"] == "knee" and p["library"] == str(lib.resolve()), p
    assert p["sha256"] == hashlib.sha256(lib.read_bytes()).hexdigest(), p
    assert p["name"] == "test knee law" and p["version"] == "test 1" and p["abi_version"] == 1, p
    assert p["flags"] == {"thread_safe": True, "symmetric_tangent": True, "isotropic": True}, p
    assert p["coenergy"] is False and p["state_size"] == 0 and p["evaluate_H"] is False, p
    assert p["parameters"] == {"mu_r": 1000.0, "B_sat_T": 2.0} and p["B_max_T"] is None, p
    c = p["checks"]
    assert c["sample"]["B_max_T"] == 100.0 and c["sample"]["points"] == 202, c
    for k in ("tangent", "energy"):
        assert c[k]["tolerance"] == 1e-6 and 0 <= c[k]["max"] <= 1e-8, c[k]


def test_a_pinned_sha256(plugins, tmp_path):
    """bh.sha256: the right digest solves; another is refused before the library is opened (its marker stays empty)."""
    lib = plugins["knee"]
    good = with_plugin(sphere_2d(), "knee", lib)
    good["materials"]["knee"]["bh"]["sha256"] = hashlib.sha256(lib.read_bytes()).hexdigest()
    assert solve(good, tmp_path, "sha_ok").code == 0
    bad = copy.deepcopy(good)
    bad["materials"]["knee"]["bh"]["sha256"] = "0" * 64
    r = solve(bad, tmp_path, "sha_bad")
    det = assert_refused(r, "law.plugin_refused", "/materials/knee/bh", "sha256")
    assert det["expected"] == "0" * 64 and det["found"] == good["materials"]["knee"]["bh"]["sha256"], det
    assert r.marker() == [], "not even opened"


@pytest.mark.parametrize("variant, params, check", [
    ("knee", {"jacobian_scale": 1.001}, "tangent"),
    ("knee", {"slope_above_T": 3.0, "slope_factor": 1.5}, "admissibility"),
    ("knee", {"nan_from_T": 2.9, "nan_to_T": 3.1}, "finite"),
    ("knee", {"fail_create": 1}, "create"),
    ("knee_v2", {}, "abi_version"),
    ("knee_no_entry", {}, "entry"),
    ("tensor_asym_claims_sym", {}, "symmetry"),
], ids=["tangent", "admissibility", "finite", "create", "version", "entry", "symmetry"])
def test_load_time_refusals_reach_the_command_line(plugins, tmp_path, variant, params, check):
    doc = with_plugin(sphere_2d(), "knee", plugins[variant], **params)
    if variant.startswith("tensor"):
        doc["materials"]["knee"]["bh"]["parameters"] = {}
    det = assert_refused(solve(doc, tmp_path, "ref"), "law.plugin_refused", "/materials/knee/bh", check)
    assert det["library"] == str(plugins[variant].resolve()), det


def test_a_missing_library_is_refused_at_solve(tmp_path):
    doc = with_plugin(sphere_2d(), "knee", tmp_path / "no_such_library.so")
    det = assert_refused(solve(doc, tmp_path, "missing"), "law.plugin_refused", "/materials/knee/bh", "open")
    assert det["message"], det


def test_the_initial_slope_beside_the_law_is_checked_at_solve(plugins, tmp_path):
    """A material-level mu_r beside a plug-in law: more than 10 % from the law's initial slope is refused at solve
    (law.initial_slope_mismatch, as for an object law), within 10 % it is replaced by the law's (same bits as the
    built-in law with the law's mu_r)."""
    doc = with_plugin(sphere_2d(), "knee", plugins["knee"])
    doc["materials"]["knee"]["mu_r"] = 2000.0
    assert_refused(solve(doc, tmp_path, "slope"), "law.initial_slope_mismatch", "/materials/knee/mu_r")
    near = with_plugin(sphere_2d(), "knee", plugins["knee"])
    near["materials"]["knee"]["mu_r"] = 1050.0
    a = solve(near, tmp_path, "near")
    b = solve(sphere_2d(), tmp_path, "builtin", allow=False)
    assert a.code == 0 and b.code == 0
    assert not differences(a.results, b.results), differences(a.results, b.results)[:5]
    # the material's mu_r is read by the linear initial guess (the law elements start linear at 1/(mu0 mu_r)); the
    # default guess of this design does not read it, so the replaced value is compared from that guess too
    a = solve(with_solver(near, initial_guess="linear"), tmp_path, "near_linear")
    b = solve(with_solver(sphere_2d(), initial_guess="linear"), tmp_path, "builtin_linear", allow=False)
    assert a.code == 0 and b.code == 0
    assert not differences(a.results, b.results), differences(a.results, b.results)[:5]


@pytest.mark.parametrize("variant, feature", [("knee_vector", "isotropic"), ("tensor_asym", "symmetric_tangent"),
                                              ("knee_state", "state_size")])
def test_laws_the_engines_cannot_use_yet_are_refused_after_loading(plugins, tmp_path, variant, feature):
    """A plug-in law that is not isotropic, that declares a tangent that is not symmetric, or that declares law state
    loads and passes its checks, and the engine refuses it (route.not_implemented, naming the feature) before meshing;
    the library is created and destroyed (the refusal is the engine's, not the loader's)."""
    doc = with_plugin(sphere_2d(), "knee", plugins[variant])
    if variant.startswith("tensor"):
        doc["materials"]["knee"]["bh"]["parameters"] = {}
        doc["materials"]["knee"].pop("mu_r")
    r = solve(doc, tmp_path, variant)
    det = assert_refused(r, "route.not_implemented", "/materials/knee/bh")
    assert det.get("feature") == feature, det
    assert kinds(r.marker())[:3] == ["load", "create", "destroy"], r.marker()


@needs_3d
def test_laws_the_3d_engine_cannot_use_yet_are_refused(plugins, tmp_path):
    doc = with_plugin(sphere_3d(), "fe", plugins["knee_vector"])
    det = assert_refused(solve(doc, tmp_path, "v3d"), "route.not_implemented", "/materials/fe/bh")
    assert det.get("feature") == "isotropic", det


def test_a_plugin_data_end_is_reported_as_for_an_object_law(plugins, tmp_path):
    """A plug-in that declares the end of its data (B_max_T 1 T) where the converged sphere is at 2.33 T: the solve is
    the built-in law's (the data end changes no value) and the converged state's use of the continuation is reported
    (law.extrapolated at the law, with the count and the largest |B|)."""
    a = solve(with_plugin(sphere_2d(), "knee", plugins["knee"], B_max_T=1.0), tmp_path, "end")
    b = solve(sphere_2d(), tmp_path, "builtin", allow=False)
    assert a.code == 0 and b.code == 0
    fa = [f for f in a.results.get("findings", []) if f.get("code") == "law.extrapolated"]
    assert len(fa) == 1 and fa[0]["where"] == "/materials/knee/bh", a.results.get("findings")
    a2, b2 = copy.deepcopy(a.results), copy.deepcopy(b.results)
    for k in ("findings", "warnings"):
        a2.pop(k, None)
        b2.pop(k, None)
    # the region statistics record the data end too (the volume fraction and the points beyond it): only there
    for r in (a2, b2):
        for st in r["static"]["nonlinear"].get("regions", {}).values():
            st.pop("beyond_data_fraction", None)
            st.pop("extrapolated_points", None)
    ra = a.results["static"]["nonlinear"]["regions"]["ball"]
    assert ra["extrapolated_points"] > 0 and ra["beyond_data_fraction"] > 0, ra
    assert not differences(a2, b2), differences(a2, b2)[:5]


# ==================================================================================================== 3. threads
def sphere_2d_fine() -> dict:
    """sphere_2d() meshed at 5 mm in the ball (about 1000 iron elements): the 2D assembly hands out elements in chunks of
    256 (schedule(dynamic, 256)), so the 90 iron elements of the 20 mm mesh are one chunk, evaluated by one thread."""
    import _axi_background_cases as AC
    d = AC.sphere_design("knee", 1.0, 0.005)
    d["materials"] = {"knee": d["materials"]["knee"]}
    return d


THREAD_CASES = {"poloidal_assembly": lambda: (sphere_2d_fine(), "knee"),
                "toroidal_only": lambda: (toroidal_block(), "soft_iron"),
                "pickup_and_rf": lambda: (g0("iron_knee_axi"), "soft_iron")}


@pytest.mark.parametrize("case", list(THREAD_CASES))
def test_a_plugin_without_thread_safety_is_refused_when_the_solve_has_threads(plugins, tmp_path, case):
    """Four OpenMP threads and a plug-in that does not declare thread safety: refused at load (check thread_safety,
    declared false, 4 threads), before meshing, never entered by two threads at once, whichever threaded regions the
    design reaches: the poloidal assembly; the static toroidal field only (its energy region, the peak fields); a pickup
    (its RF problems, the coupling region)."""
    doc, mat = THREAD_CASES[case]()
    r = solve(with_plugin(doc, mat, plugins["knee_unsafe"]), tmp_path, case, threads=4)
    det = assert_refused(r, "law.plugin_refused", f"/materials/{mat}/bh", "thread_safety")
    assert det["declared"] is False and det["threads"] == 4, det
    s = last_stats(r.marker())
    assert s["max_concurrent"] <= 1 and s["engine_evaluations"] == 0, s
    assert "OMP_NUM_THREADS=1" in r.status.get("hint", "") + r.status.get("error", ""), r.status


@needs_3d
def test_a_plugin_without_thread_safety_is_refused_in_3d_with_threads(plugins, tmp_path):
    r = solve(with_plugin(sphere_3d(), "fe", plugins["knee_unsafe"]), tmp_path, "u3d", threads=4)
    det = assert_refused(r, "law.plugin_refused", "/materials/fe/bh", "thread_safety")
    assert det["threads"] == 4


def test_a_plugin_without_thread_safety_solves_on_one_thread(plugins, tmp_path):
    """One thread: the same plug-in loads and gives the bits of the thread-safe knee plug-in (and of the built-in law)."""
    a = solve(with_plugin(sphere_2d(), "knee", plugins["knee_unsafe"]), tmp_path, "one", threads=1)
    b = solve(sphere_2d(), tmp_path, "builtin", allow=False, threads=1)
    assert a.code == 0 and b.code == 0, a.status
    assert not differences(a.results, b.results)
    assert last_stats(a.marker())["max_concurrent"] == 1


@pytest.mark.skipif(not OPENMP, reason="a build without OpenMP has no threaded region")
@pytest.mark.parametrize("case", ["poloidal_assembly", "toroidal_only", "pickup_and_rf"])
def test_the_threaded_regions_evaluate_the_law_concurrently(plugins, tmp_path, case):
    """The precondition that gives the refusals above their meaning: with four threads, the thread-safe knee plug-in
    (each thread's first engine evaluation waits up to 200 ms for another) is evaluated by the engine on several threads
    at once in each of these designs."""
    doc, mat = THREAD_CASES[case]()
    r = solve(with_plugin(doc, mat, plugins["knee"], rendezvous=1), tmp_path, case, threads=4)
    assert r.code == 0, r.status
    s = last_stats(r.marker())
    assert s["engine_max_concurrent"] >= 2 and s["engine_threads"] >= 2, s


# =========================================================== 4. non-finite laws, inconsistent energies: real producers
def test_a_law_not_finite_beyond_its_sample_ends_the_2d_solve_with_law_not_finite(plugins, tmp_path):
    """The knee sphere in a uniform 400 T: the total field in the iron is 400 T at the start and 401.3 T at the solution
    (closed form B0 + 2 Js / 3), so a plug-in that is NaN beyond 150 T (where its load check does not look) gives a
    non-finite residual at the first iterate: reason law_not_finite, the results written finite and marked, exit 3, no
    continuation. Precondition: the built-in law converges there."""
    N = newton_cases()
    ok = solve(sphere_2d(400.0), tmp_path, "builtin", allow=False)
    assert ok.code == 0 and ok.results["static"]["nonlinear"]["converged"] is True
    r = solve(with_plugin(sphere_2d(400.0), "knee", plugins["knee"], nan_from_T=BEYOND_T), tmp_path, "nan")
    assert r.code == 3, (r.code, r.status)
    nl = r.results["static"]["nonlinear"]
    assert nl["converged"] is False and nl["reason"] == "law_not_finite" and "continuation" not in nl, nl
    # the outputs that evaluate the law at the written state are null, exactly those (beyond the nulls of the built-in
    # law's run, which are its own: an energy that a design with a background does not define)
    extra = null_paths(r.results) - null_paths(ok.results) - {"/plugins/0/B_max_T"}
    assert extra == LAW_NOT_FINITE_NULLS_2D, sorted(extra)
    N.assert_marked_not_converged(r.results, "law_not_finite")
    assert r.status["status"] == "not_converged" and r.status["reason"] == "law_not_finite", r.status


def test_a_failure_status_beyond_the_sample_is_law_not_finite(plugins, tmp_path):
    r = solve(with_plugin(sphere_2d(400.0), "knee", plugins["knee"], status_from_T=BEYOND_T), tmp_path, "status")
    assert r.code == 3, r.status
    assert r.results["static"]["nonlinear"]["reason"] == "law_not_finite"


def test_an_energy_that_does_not_integrate_H_collapses_the_2d_line_search(plugins, tmp_path):
    """The 400 T sphere from the linear initial guess (iron at mu_r 1000: about 1200 T inside), whose Newton step lowers
    the iron's field towards 401.3 T everywhere (uniform inside), with a plug-in whose energy beyond 150 T is
    -1000 times its integral there: the merit rises along every trial step (the iron's true energy falls, convexly), so
    no step is accepted: line_search_collapsed at iteration 0, the directional-derivative check fails conclusively, no
    continuation, marks. Precondition: the consistent plug-in converges from the same guess with a full first step."""
    N = newton_cases()
    good = solve(with_solver(with_plugin(sphere_2d(400.0), "knee", plugins["knee"]), initial_guess="linear"),
                 tmp_path, "good")
    assert good.code == 0, good.status
    h = good.results["static"]["poloidal"]["solver"]["history"]
    assert h[0]["step"] == 1.0 and h[1]["residual"] < 1e-3 * h[0]["residual"], h[:3]
    doc = with_solver(with_plugin(sphere_2d(400.0), "knee", plugins["knee"], energy_factor_above_T=BEYOND_T,
                                  energy_factor=-1000.0), initial_guess="linear")
    r = solve(doc, tmp_path, "collapse")
    assert r.code == 3, r.status
    nl = r.results["static"]["nonlinear"]
    assert nl["converged"] is False and nl["reason"] == "line_search_collapsed" and nl["newton_iterations"] == 1, nl
    chk = nl["directional_derivative_check"]
    assert chk["passed"] is False and chk["conclusive"] is True and chk["relative_difference"] > 1.0, chk
    assert "continuation" not in nl, nl
    N.assert_marked_not_converged(r.results, "line_search_collapsed")


@pytest.mark.parametrize("case", ["toroidal_block", "toroidal_flux"])
@pytest.mark.parametrize("defect", ["nan", "flat"])
def test_the_toroidal_secant_iteration_with_a_law_that_fails_beyond_its_sample(plugins, tmp_path, case, defect):
    """Iron in a static toroidal field beyond 150 T everywhere (H = NI / (2 pi r); the flux-constrained case beyond
    6000 T), with a plug-in that is NaN, or constant (never reaching the iron's H), beyond 150 T: the secant iteration
    ends with converged false and reason law_not_finite, the results are marked and finite, exit 3, in bounded time.
    Before: B_of_H returned a finite B whose H is NaN (or never returned, for the constant law), and a NaN change of
    the iterate read as converged. Precondition: the built-in law converges, every sampled point of the block beyond
    150 T."""
    N = newton_cases()
    doc = toroidal_block() if case == "toroidal_block" else toroidal_flux()
    ok = solve(doc, tmp_path, "builtin", allow=False)
    assert ok.code == 0 and ok.results["static"]["toroidal"]["solver"]["converged"] is True
    res = axmp.Design(doc).solve(workdir=str(tmp_path / "builtin_py"), verbose=0)
    s = res.sample(*BLOCK_POINTS)
    assert min(abs(float(b)) for b in s["Bphi"]) > BEYOND_T, list(s["Bphi"])
    params = {"nan_from_T": BEYOND_T} if defect == "nan" else {"flat_above_T": BEYOND_T}
    r = solve(with_plugin(doc, "soft_iron", plugins["knee"], **params), tmp_path, f"{defect}")
    assert r.code == 3, (r.code, r.status)
    sv = r.results["static"]["toroidal"]["solver"]
    assert sv["converged"] is False and sv["reason"] == "law_not_finite", sv
    assert all_finite(r.results["static"]["toroidal"]), r.results["static"]["toroidal"]
    N.assert_marked_not_converged(r.results, "law_not_finite")


@needs_3d
def test_a_law_not_finite_beyond_its_sample_ends_the_3d_solve_with_law_not_finite(plugins, tmp_path):
    N = newton_cases()
    ok = solve(sphere_3d(400.0), tmp_path, "builtin", allow=False)
    assert ok.code == 0 and ok.results["static"]["nonlinear"]["converged"] is True
    r = solve(with_plugin(sphere_3d(400.0), "fe", plugins["knee"], nan_from_T=BEYOND_T), tmp_path, "nan3d")
    assert r.code == 3, r.status
    nl = r.results["static"]["nonlinear"]
    assert nl["reason"] == "law_not_finite" and "continuation" not in nl, nl
    N.assert_marked_not_converged(r.results, "law_not_finite")
    extra = null_paths(r.results) - null_paths(ok.results) - {"/plugins/0/B_max_T"}
    assert extra == LAW_NOT_FINITE_NULLS_3D, sorted(extra)


@needs_3d
def test_an_energy_that_does_not_integrate_H_collapses_the_3d_line_search(plugins, tmp_path):
    N = newton_cases()
    good = solve(with_solver(with_plugin(sphere_3d(400.0), "fe", plugins["knee"]), initial_guess="linear"),
                 tmp_path, "good3d")
    assert good.code == 0 and good.results["static"]["nonlinear"]["converged"] is True, good.status
    doc = with_solver(with_plugin(sphere_3d(400.0), "fe", plugins["knee"], energy_factor_above_T=BEYOND_T,
                                  energy_factor=-1000.0), initial_guess="linear")
    r = solve(doc, tmp_path, "collapse3d")
    assert r.code == 3, r.status
    nl = r.results["static"]["nonlinear"]
    assert nl["reason"] == "line_search_collapsed" and nl["newton_iterations"] == 1, nl
    assert nl["directional_derivative_check"]["passed"] is False, nl["directional_derivative_check"]
    N.assert_marked_not_converged(r.results, "line_search_collapsed")


# ======================================================================================================= 5. 3D, MPI
@needs_3d
def test_a_knee_plugin_3d_solve_is_bit_identical_to_the_built_in_law(plugins, tmp_path):
    ref = solve(sphere_3d(), tmp_path, "builtin", allow=False)
    pl = solve(with_plugin(sphere_3d(), "fe", plugins["knee"]), tmp_path, "plugin")
    assert ref.code == 0 and pl.code == 0, pl.status
    assert not differences(ref.results, pl.results), differences(ref.results, pl.results)[:10]


@needs_3d
@needs_mpi
def test_two_ranks_load_the_plugin_and_match_the_built_in_law(plugins, tmp_path):
    """Two ranks: every rank loads the plug-in (two loads in the marker), and the results equal the built-in law's on two
    ranks bit for bit."""
    import _mpi_launch
    if not _mpi_launch.available():
        pytest.skip(_mpi_launch.skip_reason())
    pre = _mpi_launch.command(2)
    env = _mpi_launch.environment(pre)
    ref = solve(sphere_3d(), tmp_path, "builtin2", allow=False, prefix=pre, env=env)
    pl = solve(with_plugin(sphere_3d(), "fe", plugins["knee"]), tmp_path, "plugin2", prefix=pre, env=env)
    assert ref.code == 0 and pl.code == 0, (pl.code, pl.status, pl.proc.stderr[-800:])
    assert kinds(pl.marker()).count("load") == 2 and kinds(pl.marker()).count("create") == 2, pl.marker()
    assert not differences(ref.results, pl.results), differences(ref.results, pl.results)[:10]


@needs_3d
@needs_mpi
def test_a_refusal_on_one_rank_is_a_refusal_on_every_rank(plugins, tmp_path):
    """create fails on rank 1 only: every rank refuses together (no rank left waiting), with the code and the check."""
    import _mpi_launch
    if not _mpi_launch.available():
        pytest.skip(_mpi_launch.skip_reason())
    pre = _mpi_launch.command(2)
    env = _mpi_launch.environment(pre)
    r = solve(with_plugin(sphere_3d(), "fe", plugins["knee"], fail_create_on_rank=1), tmp_path, "rank1",
              prefix=pre, env=env)
    det = assert_refused(r, "law.plugin_refused", "/materials/fe/bh", "create")
    assert "rank 1" in det.get("message", ""), det


# ========================================================================================================== 6. docs
def notes_since_0_2_0() -> str:
    """The CHANGELOG's notes since the 0.2.0 release: from its first section ("## Unreleased" before a release is cut,
    "## 0.3.0 (date)" after) up to the heading of 0.2.0, whichever name the first section has."""
    text = (ROOT / "CHANGELOG.md").read_text()
    m = re.search(r"^## (Unreleased|0\.3\.0)\b", text, re.MULTILINE)
    assert m, "no '## Unreleased' or '## 0.3.0' section in CHANGELOG.md"
    end = text.find("\n## 0.2.0", m.start())
    assert end > m.start(), "no '## 0.2.0' section after the current notes in CHANGELOG.md"
    return text[m.start():end]


def test_the_docs_name_the_interface():
    docs = "\n".join(p.read_text() for p in (ROOT / "docs").rglob("*.md"))
    for s in ("--allow-plugins", "allow_plugins", "axmp_magnetic_law_v1", "law.plugin_refused", "law.plugin_not_allowed",
              "AXMP_LAW_THREAD_SAFE", "OMP_NUM_THREADS=1"):
        assert s in docs, s
    assert "plug-in" in notes_since_0_2_0().lower()
    assert "--allow-plugins" in (ROOT / "llms.txt").read_text()


# ================================================ 7. the magnetic loads of the mechanics, the co-energy and the forces
# The mechanics loads a structural magnetic body with the Maxwell traction of its faces and the interior stress
# tau = sym(H B^T) - pi I, H from the law (pi = H . B - w, the law's energy, in the Minkowski form); the static results
# carry the co-energy (no background) or the interaction potential (a background), and the forces of magnetic bodies.
# References: the built-in law (bit for bit, as above), and for a law that is not finite at the static field the
# design format's rule that no output evaluating the law there is a number.
def _with_mechanical(doc: dict, src: dict, material: str) -> dict:
    """`doc` with the material's mechanical block copied from `src` (the law substitutions above keep only the law)."""
    d = copy.deepcopy(doc)
    d["materials"][material]["mechanical"] = copy.deepcopy(src["materials"][material]["mechanical"])
    return d


def mech_iron_axi(form: str = "dipole", NI: float | None = None) -> dict:
    """G0's knee core (mu_r 1000, B_sat 1.5 T, structural) driven by a solenoid pack (structural, apart from it)."""
    d = g0("mechanics_iron_axi")
    d["mechanics"]["magnetic_stress_form"] = form
    if NI is not None:
        d["windings"][0]["ampere_turns"] = float(NI)
    return d


def mech_ball_3d(B0: float | None = None) -> dict:
    """A knee ball (mu_r 1000, B_sat 2 T, radius 0.1 m, fully supported) in a uniform field plus a gradient."""
    import _forces_energy_cases as FC
    return FC.design("3d_mech_ball", B0)


def _without_smooth_finding(results: dict) -> dict:
    """The object knee's parse-time finding law.not_smooth (a C0 law), which a plug-in does not carry, left out."""
    r = copy.deepcopy(results)
    smooth = [f for f in r.get("findings", []) if f.get("code") == "law.not_smooth"]
    assert len(smooth) == 1, r.get("findings")
    r["findings"] = [f for f in r["findings"] if f.get("code") != "law.not_smooth"]
    if not r["findings"]:
        r.pop("findings")
    r["warnings"] = [w for w in r.get("warnings", []) if not w.startswith("law.not_smooth:")]
    return r


@pytest.mark.parametrize("form", ["dipole", "minkowski"])
def test_a_knee_plugin_loads_the_2d_mechanics_as_the_built_in_law(plugins, tmp_path, form):
    """The saturated core's magnetic loads (the traction, the interior stress with H = nu(|B|) B and, in the Minkowski
    form, the law's energy), the net-load correction to its volume-form force, the co-energy and the forces: every
    number of results.json of the plug-in solve equals the built-in object knee's bit for bit (one thread, the same
    mesh; the object form because a plug-in is an object law, as above). Tolerance 0: the plug-in is the knee's
    arithmetic, and both laws reach the loads through one evaluation path."""
    doc = mech_iron_axi(form)
    ref = solve(_with_mechanical(with_object_knee(doc, "soft_iron"), doc, "soft_iron"), tmp_path, "builtin",
                allow=False)
    assert ref.code == 0, ref.proc.stdout[-800:]
    pl = solve(_with_mechanical(with_plugin(doc, "soft_iron", plugins["knee"]), doc, "soft_iron"), tmp_path, "plugin")
    assert pl.code == 0, (pl.proc.stdout[-800:], pl.status)
    mech = pl.results["mechanics"]
    assert mech["magnetic_traction_bodies"] == ["core"] and mech["magnetic_stress_form"] == form, mech
    assert mech["regions"]["core"]["von_mises_max_Pa"] > 0, mech["regions"]["core"]
    assert math.isfinite(pl.results["static"]["poloidal"]["coenergy_J"])
    diff = differences(_without_smooth_finding(ref.results), pl.results)
    assert not diff, diff[:10]


@needs_3d
def test_a_knee_plugin_loads_the_3d_mechanics_as_the_built_in_law(plugins, tmp_path):
    """The 3D ball in a gradient background: the interaction potential (w(B_tot) of the law), the volume-form force, the
    mechanics' traction, interior stress and net-load correction equal the built-in knee law's bit for bit (tolerance 0,
    as above)."""
    doc = mech_ball_3d()
    ref = solve(doc, tmp_path, "builtin3", allow=False)
    assert ref.code == 0, ref.proc.stdout[-800:]
    pl = solve(_with_mechanical(with_plugin(doc, "fe", plugins["knee"]), doc, "fe"), tmp_path, "plugin3")
    assert pl.code == 0, (pl.proc.stdout[-800:], pl.status)
    assert math.isfinite(pl.results["static"]["interaction_potential_J"])
    assert pl.results["mechanics"]["magnetic_traction_bodies"] == ["ball"], pl.results["mechanics"]
    diff = differences(ref.results, pl.results)
    assert not diff, diff[:10]


def _assert_mechanics_refused_for_the_law(r: Run, bodies: list):
    """A law_not_finite solve whose mechanics loads magnetic material: results written and marked, mechanics null
    (present), the coded warning in findings and in warnings, no other line of the mechanics."""
    N = newton_cases()
    assert r.code == 3, (r.code, r.status)
    N.assert_marked_not_converged(r.results, "law_not_finite")
    assert "mechanics" in r.results and r.results["mechanics"] is None, r.results.get("mechanics")
    found = [f for f in r.results.get("findings", []) if f.get("code") == "mechanics.load_not_finite"]
    assert len(found) == 1 and found[0]["kind"] == "warning" and found[0]["where"] == "/mechanics", found
    det = json.loads(found[0]["details"]) if isinstance(found[0]["details"], str) else found[0]["details"]
    assert det["static_reason"] == "law_not_finite" and det["magnetic_traction_bodies"] == bodies, det
    lines = [w for w in r.results["warnings"] if "mechanics" in w]
    assert len(lines) == 1 and lines[0].startswith("mechanics.load_not_finite: mechanics: the loads of the elasticity "
                                                   "are not finite (the magnetic loads of"), lines


def test_the_2d_mechanics_at_a_law_not_finite_state_is_null_with_a_code(plugins, tmp_path):
    """The core driven at 3e8 ampere-turns from the linear initial guess (about 1.3 kT in the iron at mu_r 1000), with a
    plug-in that is NaN beyond 150 T: the static solve ends with law_not_finite at a state where the law is NaN in the
    core, so the core's traction and interior stress are not numbers. Before: the elasticity was solved with them, and
    the core read u_max_m -1, von_mises_max_Pa -1 and every stress 0 (the extremes skip NaN). Precondition: the
    built-in law's run has a finite mechanics."""
    doc = mech_iron_axi(NI=3e8)
    doc["solver"] = {"static": {"initial_guess": "linear"}}
    ok = solve(doc, tmp_path, "builtin_big", allow=False)
    assert ok.code == 0 and all_finite(ok.results["mechanics"]), ok.status
    r = solve(_with_mechanical(with_plugin(doc, "soft_iron", plugins["knee"], nan_from_T=BEYOND_T), doc, "soft_iron"),
              tmp_path, "nan_mech")
    _assert_mechanics_refused_for_the_law(r, ["core"])
    assert r.results["static"]["poloidal"]["coenergy_J"] is None


@needs_3d
def test_the_3d_mechanics_at_a_law_not_finite_state_is_null_with_a_code(plugins, tmp_path):
    """The 3D ball in 400 T plus the gradient, with the plug-in NaN beyond 150 T (the drive's first iterate already beyond
    it): law_not_finite, and the mechanics, whose loads take the law there, is not solved. Before (the guard removed):
    the elasticity ran with the NaN loads, and the fully supported ball read von_mises_max_Pa -1 and every stress 0."""
    doc = mech_ball_3d(400.0)
    r = solve(_with_mechanical(with_plugin(doc, "fe", plugins["knee"], nan_from_T=BEYOND_T), doc, "fe"), tmp_path,
              "nan_mech3")
    _assert_mechanics_refused_for_the_law(r, ["ball"])
    assert r.results["static"]["interaction_potential_J"] is None


def core_in_shell_3d(B0: float) -> dict:
    """A superconducting ball (radius 0.05 m) in a knee-law shell (outer radius 0.08 m) in a uniform field plus a
    gradient: one cluster of touching bodies, a superconductor touching magnetic material."""
    import _forces_energy_cases as FC
    mc = FC._mc
    d = FC.design("3d_ball_knee_1_coarse", B0)
    d["name"], d["materials"] = "core_shell3d", {"fe": dict(mc.KNEE)}
    d["regions"] = [{"name": "shell", "solid": mc.sph([0, 0, 0], 0.08), "material": "fe"},
                    {"name": "core", "solid": mc.sph([0, 0, 0], 0.05), "material": "nb"}]
    d["mesh"]["surface_size"] = 0.02
    return d


NOT_FINITE_TOKEN = re.compile(r"(?<![A-Za-z_])-?(nan|inf)(?![A-Za-z_])", re.IGNORECASE)


@pytest.mark.parametrize("case", ["iron_knee_axi", pytest.param("core_shell_3d", marks=needs_3d)])
def test_the_force_findings_at_a_law_not_finite_state_print_no_number_that_is_not_finite(plugins, tmp_path, case):
    """A cluster with a superconductor touching iron always carries forces.contact_split; at a law_not_finite state the
    bodies' surface forms take the law (NaN there), so their sum and the residual are not numbers. The finding says so
    in words, and no line of the force and mechanics findings prints nan or inf (before: "add up to -nan N ... nan % of
    the largest force"). G0's iron_knee_axi at NI = 1e8 A from the linear guess (its core touches the pickup ring), and
    a 3D superconducting ball in a knee shell in 400 T plus the gradient, with the plug-in NaN beyond 150 T."""
    if case == "iron_knee_axi":
        doc = with_solver(g0("iron_knee_axi"), initial_guess="linear")
        doc["parameters"]["NI"] = 1e8
        doc = with_plugin(doc, "soft_iron", plugins["knee"], nan_from_T=BEYOND_T)
    else:
        doc = with_plugin(core_in_shell_3d(400.0), "fe", plugins["knee"], nan_from_T=BEYOND_T)
    r = solve(doc, tmp_path, case)
    assert r.code == 3 and r.status["reason"] == "law_not_finite", (r.code, r.status)
    split = [f for f in r.results.get("findings", []) if f.get("code") == "forces.contact_split"]
    assert len(split) == 1 and "their forces are not finite" in split[0]["error"], split
    lines = [w for w in r.results["warnings"] if w.startswith(("forces.", "mechanics."))]
    lines += [f["error"] for f in r.results.get("findings", []) if f.get("code", "").startswith(("forces.", "mechanics."))]
    assert lines and not [s for s in lines if NOT_FINITE_TOKEN.search(s)], lines


# ============================================ 8. the full wave: an object law's reversible data, a plug-in's included
# A full-wave sweep through an object magnetic law (a plug-in is one) takes the law's reversible small-signal data at
# the static field that biases each point (bh.small_signal model "reversible", rows covering every swept frequency);
# without such data the parser refuses the sweep (law.reversible_data_required). References: the built-in object knee
# law with the same data (bit for bit), and for a law that is not finite at the static state the rule of the problems
# linearized about it (the data without the static field, as the pickup's).
FW_MU_P, FW_MU_T = 2.0 + 1.0j, 30.0 + 5.0j   # anisotropic complex data: the bias direction and magnitude matter
# Z at a law_not_finite state against the same core at 1e-9 ampere-turns (a bias of 1e-13 T): the reference's own bias
# moves Z linearly (measured 2D: 4.5e-8, 4.5e-11, 5.2e-14 at 1e-6, 1e-9, 1e-12 ampere-turns; the last is round-off), so
# 4.5e-11 here (3D, one rank: 5.0e-11; 0 against 0 ampere-turns, which the 3D engine accepts); 1e-9 is 20x that, while
# the written state's bias (about 1e5 T, beyond the data's last column) is the anisotropic tensor, an order-one change.
FW_NAN_TOL = 1e-9
# Gamma of the copper disk inside the core (iron on its field side: the wall losses take the object law's data at the
# same bias), the same comparison: measured 6.0e-10 (2D and 3D) at 1e-9 ampere-turns; 1e-8 is 17x that.
FW_NAN_GAMMA_TOL = 1e-8


def _fw_cases():
    import _fullwave_permeability_cases as FC
    return FC


def fw_knee(plugin_lib: Path | None = None, small_signal: bool = True, **params) -> dict:
    """An iron material of the knee law (mu_r 1000, B_sat 2 T) with reversible data, as the built-in object knee or as the
    knee plug-in (its other parameters plant defects)."""
    p = {"mu_r": 1000.0, "B_sat_T": 2.0}
    bh = {"law": "knee", **p, "allow_c0": True} if plugin_lib is None else plugin_bh(plugin_lib, **p, **params)
    if small_signal:
        bh["small_signal"] = _fw_cases().reversible(FW_MU_P, FW_MU_T)
    return {"kind": "iron", "mu_r": 1000.0, "bh": bh}


def fw_Z(results: dict) -> list:
    return [complex(r["Z_re_ohm"], r["Z_im_ohm"]) for r in results["fullwave"]["sweep"]]


def fw_rows_finite(results: dict) -> bool:
    rows = results["fullwave"]["sweep"]
    return bool(rows) and all(math.isfinite(r["Z_re_ohm"]) and math.isfinite(r["Z_im_ohm"]) for r in rows)


@pytest.mark.parametrize("engine", ["axi", pytest.param("3d", marks=needs_3d)])
def test_a_knee_plugin_in_a_full_wave_sweep_is_the_built_in_object_law(plugins, tmp_path, engine):
    """An annular core biased by a coil (a poloidal static field), read out by a slit ring, swept: with the knee plug-in
    and reversible data, every number of results.json equals that of the built-in object knee with the same data, bit
    for bit (tolerance 0: the static field is the same law's arithmetic, and the full wave reads the material's data
    through one path), the bias included (max_bias_T > 0). Left out: the 3D sweep's process-memory records
    (fullwave.memory, each row's memory and peak_rss_*_bytes), which measure the process, not the field."""
    FC = _fw_cases()
    three = engine == "3d"
    ref = solve(FC.biased_core(fw_knee(), three_d=three), tmp_path, "builtin", allow=False)
    assert ref.code == 0, (ref.proc.stdout[-800:], ref.status)
    pl = solve(FC.biased_core(fw_knee(plugins["knee"]), three_d=three), tmp_path, "plugin")
    assert pl.code == 0, (pl.proc.stdout[-800:], pl.status)
    ss = pl.results["fullwave"]["small_signal"]["fe"]
    assert ss["model"] == "reversible" and ss["max_bias_T"] > 0.0, ss
    assert fw_rows_finite(pl.results), pl.results["fullwave"]["sweep"]
    diff = [(p, v) for p, v in differences(_without_smooth_finding(ref.results), pl.results)
            if "memory" not in p and not str(p[-1]).endswith("_bytes")]
    assert not diff, diff[:10]


def test_a_plugin_without_reversible_data_in_a_full_wave_sweep_is_refused_before_loading(plugins, tmp_path):
    """The same core with the knee plug-in and no small-signal data (the differential model): the sweep cannot take the
    static law's tangent or secant for an RF permeability, so the parser refuses it with law.reversible_data_required,
    before loading the plug-in or meshing (the plug-in's marker records nothing)."""
    FC = _fw_cases()
    r = solve(FC.biased_core(fw_knee(plugins["knee"], small_signal=False), three_d=False), tmp_path, "norev")
    det = assert_refused(r, "law.reversible_data_required", "/materials/fe/bh")
    assert det.get("model") == "differential", det
    assert kinds(r.marker()) == [], r.marker()


@pytest.mark.parametrize("engine", ["axi", pytest.param("3d", marks=needs_3d)])
def test_the_full_wave_at_a_law_not_finite_state_takes_the_data_without_the_static_field(plugins, tmp_path, engine):
    """The core driven at 1e9 ampere-turns from the linear initial guess, with the plug-in NaN beyond 150 T: the static
    solve ends with law_not_finite at a state far beyond the law (B_max_T > 150 T in the core). The full wave, a problem
    linearized about that state, takes the data without the static field (the zero-bias data, as the pickup does there):
    small_signal reports no bias, and Z and the wall losses of the copper disk inside the core (Gamma) equal those of
    the same core with almost no static field (1e-9 ampere-turns), within FW_NAN_TOL and FW_NAN_GAMMA_TOL. Before: the bias was the written state's field (about 1e5 T), not a state of the law."""
    FC = _fw_cases()
    three = engine == "3d"
    doc = FC.biased_core(fw_knee(plugins["knee"], nan_from_T=BEYOND_T), three_d=three, NI=1e9)
    doc["solver"] = {"static": {"initial_guess": "linear"}}
    r = solve(doc, tmp_path, "nan_fw")
    assert r.code == 3 and r.status["reason"] == "law_not_finite", (r.code, r.status)
    assert r.results["static"]["nonlinear"]["regions"]["core"]["B_max_T"] > BEYOND_T
    ss = r.results["fullwave"]["small_signal"]["fe"]
    if three:
        assert ss["static_field"] == "none (the law is not finite at the static state)", ss
    else:
        assert ss["static_field"] == ["none"], ss
    assert ss["max_bias_T"] == 0.0, ss
    assert fw_rows_finite(r.results), r.results["fullwave"]["sweep"]
    zero = solve(FC.biased_core(fw_knee(plugins["knee"], nan_from_T=BEYOND_T), three_d=three, NI=1e-9), tmp_path,
                 "zero_fw")
    assert zero.code == 0, (zero.proc.stdout[-800:], zero.status)
    za, zb = fw_Z(r.results), fw_Z(zero.results)
    assert len(za) == len(zb) and max(abs(a - b) / abs(b) for a, b in zip(za, zb)) < FW_NAN_TOL, (za, zb)
    ga, gb = (x.results["fullwave"]["sweep"][0]["surface_Gamma"]["disk"] for x in (r, zero))
    assert abs(ga - gb) < FW_NAN_GAMMA_TOL * abs(gb), (ga, gb)
