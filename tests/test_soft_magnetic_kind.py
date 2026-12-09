"""The material kind ``soft_magnetic`` and its older name ``iron`` (docs/design_format.md, materials): one kind under
two names.

The contract tested, route by route: a design whose soft-magnetic materials are written ``"kind": "soft_magnetic"``
gives the results of the same design written ``"kind": "iron"`` byte for byte: the exit status, stdout, the set of
files, every JSON file with its timings masked (the leaves G0 masks by name, ``tests/g0/g0.py`` ``maskable``, and the
memory measurements of the full-wave record) and every mesh file. The only leaves allowed to differ are the ones that
repeat the kind as the design wrote it (the scene's region role and the design the scene carries as given, the resolved
design's ``kind``); each of them must be the input's spelling. The routes: the axisymmetric static solve (knee and
legacy table), the toroidal static field, the mechanics with magnetic loads (axisymmetric and 3D), the critical state
(hts) with iron linearized, a background field with a nonlinear law (axisymmetric and 3D), the pickup problems of an
object law (small-signal model), the full wave through an object law with reversible data, the 3D static solve; then
``validate`` and ``resolve`` (the electromagnetic and the model parser), the schema, the law report (``axmp material``,
``Design.material_report``, ``bh.material_report``, the MCP tool), the Python ``Design`` API, the COMSOL export's B-H
curves, the GDML export's densities, the section plot and the viewer's roles.

Independent reference: the same design under the older name, which every earlier release accepted (G0 pins those
results); the comparison is exact.

Needs the compiled core and the ``axmp`` executable (``AXMP_BIN``, ``AXMP_EXE`` or a build); the 3D routes need the 3D
engine; the 3D full wave, small-signal and mechanics routes are slow (``AXMP_SLOW=1``).
"""
from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

import axionmultiphysics as axmp
from axionmultiphysics import _core
from axionmultiphysics._kinds import MATERIAL_KINDS, is_soft_magnetic, material_kind

import _fullwave_permeability_cases as FW
import _small_signal_cases as SS

ROOT = Path(__file__).resolve().parents[1]
SLOW = os.environ.get("AXMP_SLOW") == "1"
HAS_3D = bool(axmp.build_info().get("engine_3d"))
NAMES = ("iron", "soft_magnetic")

_g0spec = importlib.util.spec_from_file_location("g0_harness_soft_magnetic", ROOT / "tests" / "g0" / "g0.py")
g0 = importlib.util.module_from_spec(_g0spec)
_g0spec.loader.exec_module(g0)

# masked beyond G0's timings: the allocator and resident-set measurements of the full-wave memory record (heap_*, rss_*,
# peak_rss_*), which the operating system decides, not the solution
MEMORY_LEAF = re.compile(r"^/fullwave/(?:[\w*]+/)*(?:heap|rss|peak_rss)_\w+$")

needs_3d = pytest.mark.skipif(not HAS_3D, reason="needs a build with the 3D engine")
slow = pytest.mark.skipif(not SLOW, reason="slow (AXMP_SLOW=1)")


def respell(doc: dict, kind: str) -> dict:
    """The design with every material of the soft-magnetic kind written with ``kind``; at least one must exist."""
    d = copy.deepcopy(doc)
    n = 0
    for m in (d.get("materials") or {}).values():
        if isinstance(m, dict) and m.get("kind") in NAMES:
            m["kind"] = kind
            n += 1
    assert n, "the design has no material of the kind soft_magnetic"
    return d


def g0_design(name: str) -> dict:
    return json.loads((ROOT / "tests" / "g0" / "designs" / f"{name}.json").read_text())


def axmp_exe() -> str:
    exe = g0.find_axmp()
    if not exe:
        pytest.skip("the axmp executable was not found")
    return exe


def run(doc: dict, where: Path, *args: str, op: str = "solve") -> dict:
    """``axmp <op> design.json [-o out] args`` in ``where``, with relative paths (so that two directories give the same
    text) and the environment of the G0 harness (one thread). Returns the exit status, stdout and the files written."""
    where.mkdir(parents=True)
    (where / "design.json").write_text(json.dumps(doc, indent=1))
    out = ["-o", "out"] if op == "solve" else []
    env = {k: v for k, v in os.environ.items() if k not in g0.ENV_CLEARED}
    env.update(g0.fixed_environment())
    p = subprocess.run([axmp_exe(), op, "design.json", *out, *args], cwd=where, env=env, capture_output=True,
                       text=True, timeout=3600)
    files = {}
    if (where / "out").is_dir():
        for f in sorted((where / "out").rglob("*")):
            if f.is_file():
                files[f.relative_to(where / "out").as_posix()] = f.read_bytes()
    return {"status": p.returncode, "stdout": p.stdout, "stderr": p.stderr, "files": files}


def echo_ok(pointer: str) -> bool:
    """A leaf that repeats a material's kind as its design wrote it."""
    return pointer.rsplit("/", 1)[-1] in ("kind", "role")


def compare_json(name: str, ta: str, tb: str) -> list[str]:
    """The pointers of ``tb`` that repeat the spelling ``soft_magnetic`` where ``ta`` has ``iron``; asserts that the
    texts are identical apart from those and the timings (G0's masks by name)."""
    la, lb = dict(g0.leaves(json.loads(ta))), dict(g0.leaves(json.loads(tb)))
    assert set(la) == set(lb), (name, sorted(set(la) ^ set(lb))[:10])
    masked, echoes = [], []
    for ptr in la:
        if g0.maskable(ptr) or MEMORY_LEAF.match(ptr):
            masked.append(g0._pattern(ptr))
        elif la[ptr] != lb[ptr]:
            assert (la[ptr], lb[ptr]) == ("iron", "soft_magnetic") and echo_ok(ptr), (name, ptr, la[ptr], lb[ptr])
            echoes.append(ptr)
    pats = sorted(set(masked)) + echoes
    assert g0.masked_text(ta, pats) == g0.masked_text(tb, pats), f"{name}: the texts differ beyond the masked leaves"
    return echoes


def assert_same_run(a: dict, b: dict) -> dict:
    """Two runs of one design under the two names: the same bytes, apart from timings and the repeated spelling.
    Returns {file: [pointers of the repeated spelling]}."""
    assert a["status"] == b["status"], (a["status"], b["status"], a["stderr"][-2000:], b["stderr"][-2000:])
    assert a["stdout"] == b["stdout"]
    assert sorted(a["files"]) == sorted(b["files"])
    echoes = {}
    for name in a["files"]:
        if name.endswith(".json"):
            e = compare_json(name, a["files"][name].decode(), b["files"][name].decode())
            if e:
                echoes[name] = e
        elif name.endswith(".msh") or name.endswith(".mesh"):
            assert a["files"][name] == b["files"][name], name
    return echoes


def soft_regions(doc: dict) -> set:
    mats = doc.get("materials") or {}
    return {r["name"] for r in doc.get("regions", [])
            if is_soft_magnetic((mats.get(r.get("material")) or {}).get("kind"))}


def check_scene_roles(doc_soft: dict, run_iron: dict, run_soft: dict, echoes: dict) -> None:
    """The scene's role of every region of a soft-magnetic material is the kind as the design wrote it, with the colour
    of the kind; every other leaf of the scene is the same."""
    if "scene.json" not in run_iron["files"]:
        return
    want = soft_regions(doc_soft)
    for r, spelled in ((run_iron, "iron"), (run_soft, "soft_magnetic")):
        sc = json.loads(r["files"]["scene.json"])
        roles = {g["name"]: g["role"] for g in sc["regions"] if g["name"] in want}
        assert roles and set(roles.values()) == {spelled}, (spelled, roles)
        colors = {g["name"]: g.get("color") for g in sc["regions"] if g["name"] in want and "color" in g}
        assert all(c == "#5b5f66" for c in colors.values()), colors
    # the scene's region roles, and the design document the scene carries as it was given (/design)
    mats = {m for m, v in (doc_soft.get("materials") or {}).items() if v.get("kind") == "soft_magnetic"}
    got = set(echoes.get("scene.json", []))
    roles = {p for p in got if re.fullmatch(r"/regions/\d+/role", p)}
    assert roles and got - roles <= {f"/design/materials/{m}/kind" for m in mats}, got
    assert set(echoes) <= {"scene.json"}, echoes


# ================================================================================================ the engine routes
def _sphere_background_2d() -> dict:
    case = json.loads((ROOT / "tests" / "data" / "background_nonlinear_axi" / "sphere_uniform.json").read_text())
    return case["design"]


def _sphere_background_3d() -> dict:
    cases = json.loads((ROOT / "tests" / "data" / "background_nonlinear_3d" / "cases.json").read_text())["cases"]
    return cases["sphere_knee_0.3_coarse"]["design"]


def _mech_ball_3d() -> dict:
    import _forces_energy_cases as FE

    return FE.design("3d_mech_ball")


def _iron3d() -> dict:
    """G0's 3D iron design with its built-in material replaced by the same knee law written in the design."""
    d = g0_design("iron3d_order1")
    d.setdefault("materials", {})["core_steel"] = {"kind": "iron", "bh": "knee", "mu_r": 1000.0, "B_sat": 2.0}
    used = 0
    for r in d["regions"]:
        if r.get("material") in ("iron", "iron_knee"):
            r["material"] = "core_steel"
            used += 1
    assert used, "the 3D design has no region of a built-in iron material"
    return d


ROUTES = {
    # route: (design, extra arguments)
    "static_knee_2d": (lambda: g0_design("iron_knee_axi"), ["--scene"]),
    "static_legacy_table_2d": (lambda: g0_design("iron_table_axi"), ["--scene"]),
    "toroidal_static_2d": (lambda: g0_design("iron_toroidal_axi"), ["--scene"]),
    "mechanics_magnetic_loads_2d": (lambda: g0_design("mechanics_iron_axi"), ["--scene"]),
    "hts_with_iron_2d": (lambda: g0_design("hts_iron_axi"), ["--scene"]),
    "background_law_2d": (_sphere_background_2d, ["--scene"]),
    "pickup_small_signal_object_law_2d": (
        lambda: SS.sphere(SS.object_law("secant", curve="anhysteretic"), 0.5), ["--scene"]),
    "fullwave_object_law_2d": (lambda: FW.ring_core(FW.obj(900.0, 600.0), FW.ring_core_NI(200.0)), ["--scene"]),
}
ROUTES_3D = {
    "static_3d": (_iron3d, ["--scene"]),
    "background_law_3d": (_sphere_background_3d, ["--scene"]),
}
ROUTES_3D_SLOW = {
    "pickup_small_signal_object_law_3d": (
        lambda: SS.sphere(SS.object_law("secant", curve="anhysteretic"), 0.5, three_d=True), ["--scene"]),
    "fullwave_object_law_3d": (lambda: FW.biased_core(FW.obj(900.0, 600.0), three_d=True), ["--scene"]),
    "mechanics_magnetic_loads_3d": (_mech_ball_3d, ["--scene"]),
}


def _route(name, make, args, tmp_path):
    base = make()
    docs = {k: respell(base, k) for k in NAMES}
    runs = {k: run(docs[k], tmp_path / k, *args) for k in NAMES}
    assert runs["iron"]["status"] in (0, 3), (runs["iron"]["status"], runs["iron"]["stderr"][-3000:])
    assert "results.json" in runs["iron"]["files"], sorted(runs["iron"]["files"])
    echoes = assert_same_run(runs["iron"], runs["soft_magnetic"])
    check_scene_roles(docs["soft_magnetic"], runs["iron"], runs["soft_magnetic"], echoes)
    return runs


@pytest.mark.parametrize("name", sorted(ROUTES))
def test_a_route_gives_the_same_results_under_either_name(name, tmp_path):
    make, args = ROUTES[name]
    _route(name, make, args, tmp_path)


@needs_3d
@pytest.mark.parametrize("name", sorted(ROUTES_3D))
def test_a_3d_route_gives_the_same_results_under_either_name(name, tmp_path):
    make, args = ROUTES_3D[name]
    _route(name, make, args, tmp_path)


@needs_3d
@slow
@pytest.mark.parametrize("name", sorted(ROUTES_3D_SLOW))
def test_a_slow_3d_route_gives_the_same_results_under_either_name(name, tmp_path):
    make, args = ROUTES_3D_SLOW[name]
    _route(name, make, args, tmp_path)


# ============================================================================================ validate, resolve, schema
def test_validate_and_resolve(tmp_path):
    """``axmp validate`` prints the same text under either name; ``axmp resolve`` and ``_core.resolve`` repeat the
    spelling at the material and at each of its regions (and nowhere else), and show the built-in iron materials
    under their older name."""
    base = g0_design("iron_table_axi")
    out = {}
    for k in NAMES:
        doc = respell(base, k)
        v = run(doc, tmp_path / ("v_" + k), op="validate")
        r = run(doc, tmp_path / ("r_" + k), op="resolve")
        assert v["status"] == 0 and r["status"] == 0, (v["stdout"][-1000:], r["stdout"][-1000:])
        assert json.loads(r["stdout"]) == json.loads(_core.resolve(json.dumps(doc)))
        assert _core.validate(json.dumps(doc)) == _core.validate(json.dumps(respell(base, "iron")))
        out[k] = (v, r)
    assert out["iron"][0]["stdout"] == out["soft_magnetic"][0]["stdout"]
    echoes = compare_json("resolve", out["iron"][1]["stdout"], out["soft_magnetic"][1]["stdout"])
    res = json.loads(out["soft_magnetic"][1]["stdout"])
    mats = [m for m, v in base["materials"].items() if v.get("kind") == "iron"]
    want = {f"/materials/{m}/kind" for m in mats}
    want |= {f"/regions/{i}/kind" for i, g in enumerate(res["regions"]) if g["material"] in mats}
    assert set(echoes) == want and len(want) >= 2, (echoes, want)
    assert res["materials"]["iron"]["kind"] == res["materials"]["iron_knee"]["kind"] == "iron"


def test_the_model_parser_repeats_the_spelling_too():
    """A model document (the channel of cpp/tests/data/model) with a material of each name: the model's resolve repeats
    each spelling; the two materials are otherwise the same."""
    doc = json.loads((ROOT / "cpp" / "tests" / "data" / "model" / "channel.json").read_text())
    for k in NAMES:
        doc["materials"]["m_" + k] = {"kind": k, "bh": "knee", "mu_r": 800.0, "B_sat": 1.6}
    res = json.loads(_core.resolve(json.dumps(doc)))
    a, b = res["materials"]["m_iron"], res["materials"]["m_soft_magnetic"]
    assert a["kind"] == "iron" and b["kind"] == "soft_magnetic", (a, b)
    assert {**a, "kind": None} == {**b, "kind": None}


def test_the_schema_accepts_both_names():
    """Every list of material kinds in the schema (the design's and the model document's) has both names."""
    schema = json.loads(_core.schema())
    lists = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "enum" and isinstance(v, list) and "superconductor" in v:
                    lists.append(v)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(schema)
    assert len(lists) >= 2, lists
    for kinds in lists:
        assert set(MATERIAL_KINDS) | {"iron"} <= set(kinds), kinds
    jsonschema = pytest.importorskip("jsonschema")
    for k in NAMES:
        jsonschema.validate(respell(g0_design("iron_knee_axi"), k), schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(respell(g0_design("iron_knee_axi"), "softmagnetic"), schema)


def test_an_unknown_kind_names_soft_magnetic_and_its_older_name():
    d = respell(g0_design("iron_knee_axi"), "soft-magnetic")
    with pytest.raises(Exception) as e:
        axmp.Design(d).validate()
    text = str(e.value)
    assert "unknown material kind 'soft-magnetic'" in text, text
    hint = getattr(e.value, "hint", "") or text
    assert "soft_magnetic" in hint and "iron" in hint, hint


def test_an_object_law_on_another_kind_names_soft_magnetic():
    d = respell(g0_design("iron_knee_axi"), "iron")
    m = next(v for v in d["materials"].values() if v.get("kind") == "iron")
    m.clear()
    m.update({"kind": "linear", "mu_r": 10.0, "bh": {"law": "tanh", "Js_T": 1.8, "mu_r_initial": 5000.0}})
    with pytest.raises(Exception) as e:
        axmp.Design(d).validate()
    assert getattr(e.value, "code", "") == "law.not_applicable", e.value
    assert '"soft_magnetic"' in str(e.value), str(e.value)


def test_the_thin_layer_refusal_repeats_the_kind_as_written():
    """A thin magnetic layer of a soft-magnetic material is refused; the message repeats the kind as the design wrote
    it (the G0 corpus document of this refusal writes ``iron``)."""
    corpus = json.loads((ROOT / "tests" / "g0" / "corpus.json").read_text())
    doc = next(x["doc"] for x in corpus["documents"] if x["id"] == "thin_layer_iron")
    for k in NAMES:
        with pytest.raises(Exception) as e:
            axmp.Design(respell(doc, k)).validate()
        assert f"'shield' is of kind {k} (a B-H law)" in str(e.value), str(e.value)


# ===================================================================================================== the law report
STEEL = {"law": "froehlich_kennelly", "Js_T": 2.0, "mu_r_initial": 1.0e4, "source": "generic soft steel (Froehlich "
         "1881; Kennelly 1891)"}


def _report_doc(kind: str) -> dict:
    d = g0_design("iron_knee_axi")
    d["materials"] = {"steel": {"kind": kind, "bh": copy.deepcopy(STEEL)}, "glass": {"kind": "linear", "mu_r": 1.0}}
    for r in d["regions"]:
        if r.get("material") == "soft_iron":
            r["material"] = "steel"
    return d


def test_the_law_report_is_the_same_under_either_name(tmp_path, monkeypatch):
    """``axmp material --json``, ``Design.material_report``, ``bh.material_report`` and the MCP tool give the same
    report under either name; the report of a material of another kind is refused, naming soft_magnetic."""
    from axionmultiphysics import bh

    reports = {}
    for k in NAMES:
        doc = _report_doc(k)
        r = run(doc, tmp_path / k, "steel", "--json", "--at", "0.5,1.5", op="material")
        assert r["status"] == 0, r["stdout"][-2000:] + r["stderr"][-2000:]
        rep = axmp.Design(copy.deepcopy(doc)).material_report("steel", B_T=[0.5, 1.5])
        assert json.loads(r["stdout"]) == rep
        assert bh.material_report(copy.deepcopy(doc), "steel", B_T=[0.5, 1.5]) == rep
        t = run(doc, tmp_path / ("text_" + k), "steel", op="material")
        reports[k] = (r["stdout"], t["stdout"], rep)
        bad = run(doc, tmp_path / ("bad_" + k), "glass", op="material")
        assert bad["status"] == 1 and "law.not_applicable" in bad["stdout"] + bad["stderr"], bad
        assert "soft_magnetic" in bad["stdout"] + bad["stderr"], bad["stdout"] + bad["stderr"]
    assert reports["iron"][0] == reports["soft_magnetic"][0]
    assert reports["iron"][1] == reports["soft_magnetic"][1]
    pytest.importorskip("mcp")
    from axionmultiphysics import mcp_server as ms

    monkeypatch.setattr(ms, "WORKSPACE", tmp_path)
    monkeypatch.setattr(ms, "DESIGNS", tmp_path / "designs")
    monkeypatch.setattr(ms, "RUNS", tmp_path / "runs")
    for k in NAMES:
        assert ms.put_design("rep_" + k, _report_doc(k))["ok"]
        out = ms.material_report("rep_" + k, "steel", B_T=[0.5, 1.5])
        assert out["ok"] is True and out["report"] == reports["iron"][2], out
    assert "soft_magnetic" in ms.GUIDE
    tools = {t.name: t.description for t in asyncio.run(ms.server.list_tools())}
    assert "soft_magnetic" in tools["material_report"], tools["material_report"]


# ============================================================================================= the Python Design API
def test_the_design_api_solves_the_same(tmp_path):
    """``Design.validate``, ``Design.solve`` and ``Results.summary`` under either name: the same, apart from timings.
    The solves run in this process with one thread, as G0's (several threads reorder the sums of some checks in the last
    bits); the thread count of the session is restored."""
    import threading

    base = g0_design("iron_knee_axi")
    data, summaries = {}, {}
    for k in NAMES:
        d = axmp.Design(respell(base, k))
        d.validate()
        wd = tmp_path / k
        out = {}
        # a thread of its own: OpenMP keeps the thread count per OS thread, so the session's count is left as it is
        t = threading.Thread(target=lambda: out.update(res=d.solve(wd, verbose=0, threads=1)))
        t.start()
        t.join()
        res = out["res"]
        text = json.dumps(res.data, indent=1, sort_keys=True)
        data[k] = text.replace(str(wd.resolve()), "<OUT>").replace(str(wd), "<OUT>")
        summaries[k] = res.summary()
    assert compare_json("Results.data", data["iron"], data["soft_magnetic"]) == []
    strip = lambda s: re.sub(r"\d+(\.\d+)? ?s\b", "<t>", s)  # noqa: E731 (wall times, if any)
    assert strip(summaries["iron"]) == strip(summaries["soft_magnetic"])


# ============================================================================================ the exporters, the plots
@needs_3d
def test_the_comsol_export_writes_the_curves_under_either_name(tmp_path):
    """The COMSOL full-wave export: the B-H curve of each soft-magnetic material (a design material of each name and the
    built-in iron), and the same Java text under either name; the spec's region kinds repeat the spelling."""
    from axionmultiphysics import comsol as cx
    from axionmultiphysics import comsol_physics as cph
    import test_comsol_bh_export as T

    texts, specs = {}, {}
    for k in NAMES:
        doc = respell(T.FRAME_DOC, k)
        res = json.loads(_core.resolve(json.dumps(doc)))
        spec = cph.physics_spec(doc, res)
        assert set(spec["bh_curves"]) == {"steel", "iron"}, (k, set(spec["bh_curves"]))
        assert spec["region_kind"]["block"] == k and spec["region_kind"]["block2"] == "iron", spec["region_kind"]
        (tmp_path / k).mkdir()
        cx.write_java(res, tmp_path / k / "M.java", raw=doc, physics=spec)
        texts[k] = (tmp_path / k / "M.java").read_text()
        specs[k] = spec
    assert texts["iron"] == texts["soft_magnetic"]
    # the spec repeats the spelling where it repeats the resolved design (the material's and the region's kind)
    a, b = specs["iron"], copy.deepcopy(specs["soft_magnetic"])
    assert b["materials"]["steel"]["kind"] == b["region_kind"]["block"] == "soft_magnetic"
    b["materials"]["steel"]["kind"] = b["region_kind"]["block"] = "iron"
    assert a == b


def test_the_gdml_export_takes_the_kinds_density_under_either_name(tmp_path):
    """``Design.export_gdml``: a design material of the kind without a density takes the kind's default (7874 kg/m3)
    under either name, and the solids document and the GDML are the same."""
    import warnings

    import _partition_ref as R

    exe = g0.mesher_exe()
    if not exe or subprocess.run([exe], capture_output=True, timeout=60).returncode != 2:
        pytest.skip("needs axmp-mesher")
    out = {}
    for k in NAMES:
        d = R.design("yoke")
        d["materials"]["steel"] = {"kind": k, "bh": "knee", "mu_r": 1000.0, "B_sat": 2.0}
        n = 0
        for r in d["regions"]:
            if r.get("material") == "iron":
                r["material"] = "steel"
                n += 1
        assert n
        comp = copy.deepcopy(R.YOKE_COMPOSITION)
        comp["steel"] = comp.pop("iron")
        assert "density" not in comp["steel"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                doc = axmp.Design(d).export_gdml(tmp_path / f"{k}.gdml", composition=comp)
            except Exception as e:  # a mesher without the export mode
                if getattr(e, "code", "") == "particle.partition_unavailable":
                    pytest.skip(str(e))
                raise
        dens = {m["name"]: m["density_kg_m3"] for m in doc["materials"]}
        assert dens["steel"] == 7874.0, dens
        out[k] = (json.dumps(doc, sort_keys=True), (tmp_path / f"{k}.gdml").read_text())
    assert out["iron"] == out["soft_magnetic"]


def test_the_section_plot_shades_the_regions_of_either_name(tmp_path):
    """``plots.section`` shades a soft-magnetic region as it shades one of the older name: the same artists."""
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from axionmultiphysics import plots

    base = g0_design("iron_knee_axi")
    counts = {}
    for k in NAMES:
        r = run(respell(base, k), tmp_path / k, "--scene")
        assert r["status"] == 0, r["stderr"][-2000:]
        scene = json.loads(r["files"]["scene.json"])
        fig = plots.section(scene)
        ax = fig.axes[0]
        counts[k] = (len(ax.collections), len(ax.lines))
    assert counts["iron"] == counts["soft_magnetic"], counts


def test_the_viewer_shows_both_roles_as_one_kind():
    """viewer.js styles and labels a region of either name as the kind (the same label, colour and finish), and its
    legend has one entry for the two. (The PNG renderer: cpp/tests/test_render.cpp.)"""
    js = (ROOT / "viewer" / "src" / "viewer.js").read_text()
    roles = dict(re.findall(r"^\s+(\w+): (\{ label: [^\n]*\}),$", js, flags=re.M))
    assert "soft_magnetic" in roles and "iron" in roles, sorted(roles)
    assert roles["soft_magnetic"] == roles["iron"], roles
    assert "const kindOf = (role) => (role === 'iron' ? 'soft_magnetic' : role);" in js


def test_the_python_helper():
    assert material_kind("iron") == material_kind("soft_magnetic") == "soft_magnetic"
    assert all(material_kind(k) == k for k in MATERIAL_KINDS)
    assert material_kind("Iron") == "Iron" and material_kind(None) is None
    assert is_soft_magnetic("iron") and is_soft_magnetic("soft_magnetic")
    assert not any(is_soft_magnetic(k) for k in ("linear", "magnetic", "superconductor", "vacuum", "Iron", None))


def test_the_texts_write_soft_magnetic():
    """The documentation, examples, llms.txt, the skill and the MCP guide write the kind ``soft_magnetic``: no snippet
    writes ``"kind": "iron"``; the materials section of the design format says once that ``iron`` is the older name and
    is still accepted."""
    texts = [ROOT / "llms.txt", ROOT / "README.md", ROOT / "AGENTS.md",
             ROOT / ".claude" / "skills" / "axionmultiphysics-design" / "SKILL.md"]
    texts += sorted((ROOT / "docs").rglob("*.md")) + sorted((ROOT / "examples").rglob("*"))
    old = re.compile(r"""["']kind["']\s*:\s*\\?["']iron\\?["']|kind `iron`|kind "iron"|kind 'iron'""")
    kept = [p for p in texts if p.is_file() and p.suffix in (".md", ".txt", ".json", ".ipynb", ".py", "")]
    found = [f"{p.relative_to(ROOT)}: {m.group(0)}" for p in kept
             for m in old.finditer(p.read_text("utf-8", errors="replace"))]
    assert not found, found
    fmt = (ROOT / "docs" / "design_format.md").read_text("utf-8")
    assert fmt.count("older name `iron` is still accepted") == 1
    assert '"kind": "vacuum" | "linear" | "soft_magnetic" | "superconductor" | "conductor"' in fmt
    for p in texts[:1] + texts[3:4]:
        assert "soft_magnetic" in p.read_text("utf-8"), p
