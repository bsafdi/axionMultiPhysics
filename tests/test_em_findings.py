"""The findings of electromagnetic designs reach no existing design (interface-design.md 14.2; docs/design_format.md, results key `findings`).

An electromagnetic design (a document without ``physics``) carries a list of findings, filled by the parser and, in
later changes, by the engines. It is written, as ``findings``, into the output of ``axmp validate``, of
``Design.validate()``, of ``axmp resolve`` / ``_core.resolve`` and into results.json, and only when it is not empty.
No existing design gains a finding, so for every electromagnetic design of the source tree, and for designs written
here that use what the coming changes touch (iron with the knee and table laws, a uniform and a grid background, a 3D
design), these outputs are exactly main's: no ``findings`` key, and for ``Design.validate()`` the three keys ``ok``,
``name``, ``parameters``. The writers themselves, with findings put into a parsed design, are checked in C++
(cpp/tests/test_em_findings.cpp); G0 tier A records the command line's texts of its own corpus byte for byte.

This file needs the compiled core; the command-line checks also need ``axmp`` (AXMP_BIN, AXMP_EXE or a build
directory), and are skipped without it.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

import axionmultiphysics as axmp
from axionmultiphysics import _core

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("g0_harness_em_findings", ROOT / "tests" / "g0" / "g0.py")
g0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g0)

SOURCES = ("examples", "benchmarks/designs", "tests/g0/designs")


def _tree_designs() -> list[tuple[str, dict]]:
    out = []
    for d in SOURCES:
        for p in sorted((ROOT / d).rglob("*.json")):
            try:
                doc = json.loads(p.read_text("utf-8"))
            except (ValueError, OSError):
                continue
            if isinstance(doc, dict) and doc.get("schema") == "axionmultiphysics.design/1" and "physics" not in doc:
                out.append((str(p.relative_to(ROOT)), doc))
    return out


def _grid(nr=5, nz=5):
    r = [0.25 * i for i in range(nr)]
    z = [-0.5 + 0.25 * j for j in range(nz)]
    return {"type": "grid", "r": r, "z": z, "Br": [0.0] * (nr * nz), "Bz_grid": [0.2 + 0.01 * k for k in range(nr * nz)]}


def _written_designs() -> list[tuple[str, dict]]:
    coil = {"name": "coil", "shape": {"rect": {"r": [0.5, 0.6], "z": [-0.2, 0.2]}}, "material": "winding"}
    core = {"name": "core", "shape": {"rect": {"r": [0.0, 0.4], "z": [-0.3, 0.3]}}, "material": "iron_knee"}
    winding = {"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 3e6}
    base = {"schema": "axionmultiphysics.design/1", "regions": [coil, core], "windings": [winding],
            "mesh": {"order": 1, "size": 0.08}}
    table = {"kind": "iron", "bh": "table", "B": [0.5, 1.0, 1.5, 2.0], "H": [100, 300, 2000, 30000]}
    docs = [
        ("iron, knee law", dict(base, name="em_findings_knee")),
        ("iron, table law", dict(base, name="em_findings_table", materials={"soft": table},
                                 regions=[coil, dict(core, material="soft")])),
        ("uniform background, linear magnetic region", dict(base, name="em_findings_bg_uniform",
                                                            materials={"lin": {"kind": "linear", "mu_r": 50}},
                                                            regions=[coil, dict(core, material="lin")],
                                                            background={"type": "uniform", "Bz": 0.1})),
        ("grid background, linear magnetic region", dict(base, name="em_findings_bg_grid",
                                                         materials={"lin": {"kind": "linear", "mu_r": 50}},
                                                         regions=[coil, dict(core, material="lin")], background=_grid())),
        ("bilinear grid background", dict(base, name="em_findings_bg_bilinear",
                                          materials={"lin": {"kind": "linear", "mu_r": 50}},
                                          regions=[coil, dict(core, material="lin")],
                                          background=dict(_grid(), interpolation="bilinear"))),
    ]
    return docs


DESIGNS = _tree_designs() + _written_designs()


def test_the_sources_hold_designs():
    tree = _tree_designs()
    assert len(tree) >= 10, [n for n, _ in tree]
    assert any(d.get("symmetry") == "3d" for _, d in tree), "a 3D design is among them"


@pytest.mark.parametrize("name,doc", DESIGNS, ids=[n for n, _ in DESIGNS])
def test_validate_and_resolve_have_no_findings(name, doc):
    v = axmp.Design(json.loads(json.dumps(doc))).validate()
    assert set(v) == {"ok", "name", "parameters"}, f"{name}: Design.validate() keys {sorted(v)}"
    assert v["ok"] is True
    r = json.loads(_core.resolve(json.dumps(doc)))
    assert "findings" not in r, f"{name}: resolve has findings {r.get('findings')}"


def _axmp():
    exe = g0.find_axmp()
    if exe is None:
        pytest.skip("the axmp executable was not found (AXMP_BIN, AXMP_EXE or a build directory)")
    return exe


@pytest.mark.parametrize("name,doc", DESIGNS, ids=[n for n, _ in DESIGNS])
def test_command_line_validate_and_resolve_have_no_findings(name, doc, tmp_path):
    exe = _axmp()
    p = tmp_path / "design.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    v = subprocess.run([exe, "validate", str(p)], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stdout + v.stderr
    out = json.loads(v.stdout)
    assert set(out) == {"ok", "name", "regions", "curves", "windings"}, f"{name}: axmp validate keys {sorted(out)}"
    r = subprocess.run([exe, "resolve", str(p)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "findings" not in json.loads(r.stdout), f"{name}: axmp resolve has findings"


# The writers of the findings, by reading the sources: the unit tests put findings into a parsed design and run the
# engines, but a writer that is removed from an output the tests do not exercise would pass them.
def _src(name: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in (ROOT / "cpp" / name).read_text("utf-8").splitlines())


def test_validate_goes_through_the_findings_writer():
    cli = _src("apps/axmp.cpp")
    i = cli.find("auto d = axmp::spec::parse_design(doc);")
    assert i >= 0 and "axmp::spec::validate_json(d, true)" in cli[i:i + 400], "axmp validate (electromagnetic branch)"
    py = _src("python/bindings.cpp")
    assert "axmp::spec::validate_json(axmp::spec::parse_design(j), false)" in py, "_core.validate"
    geo = _src("src/spec.cpp")
    j = geo.find("json resolved_geometry(")
    assert j >= 0 and "write_findings(out, d.findings)" in geo[j:geo.find("\n}\n", j)], "resolved_geometry"


def test_every_result_of_the_engines_writes_the_findings():
    axi = _src("src/model.cpp")
    k = axi.find("void AxiModel::solve(")
    body = axi[k:axi.find("} catch (const SolverFailure", k)]
    assert body.rstrip().endswith("spec::write_findings(results_, d_.findings);"), "AxiModel::solve: last statement"
    m3 = _src("src/model3d.cpp")
    k = m3.find("void Model3D::run_once(")
    end = m3.find("\n}\n", k)
    run = m3[k:end]
    # the three results of Model3D::run_once: the mesh-only one, the RF-only prescribed source, the final one
    assert run.count("results_ = ") + run.count("results_={") >= 2, "the early results of Model3D::run_once"
    for start in ('results_ = {{"mesh"', 'results_={{"version"'):
        a = run.find(start)
        assert a >= 0, start
        assert "spec::write_findings(results_, d.findings);" in run[a:a + 1500].split("return;")[0], start
    # the final result: the design's findings, then those of this solve (collected apart from the design, so that an
    # adaptive cycle's re-solve does not list them twice)
    final = m3.find("spec::write_findings(R, all);")
    assert final >= 0 and m3.count("spec::write_findings(R, all);") == 1, "the final result of Model3D"
    assert "std::vector<spec::EmFinding> all = d.findings;" in m3[final - 400:final], "the final result of Model3D"
