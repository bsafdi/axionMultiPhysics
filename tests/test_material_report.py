"""The law report of a material (``axmp material``, ``Design.material_report``, ``axionmultiphysics.bh.material_report``,
the MCP tool ``material_report``; docs/design_format.md, materials): its keys, its sample, its extremes, the findings
and assumptions it states, ``--at``, ``--repair``, the legacy laws, the refusals and exit statuses, and the agreement of
the four entry points.

References: the Froehlich-Kennelly closed form B = mu0 (H + Ms H/(a + H)) (Froehlich 1881, Kennelly 1891), against which
the sample's H is checked through its residual; the sample rule of the specification (B = 0 and 401 points from 1e-4 to
10 times the law's scale, 80 per decade); the isotonic fit's definition for --repair (the repaired table must be the
law of "repair": "monotone_fit", bit for bit).

Needs the compiled core and, for the command-line tests, the axmp executable (AXMP_BIN, AXMP_EXE or a build).
"""
from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
import math
import subprocess
from pathlib import Path

import pytest

import axionmultiphysics as axmp
from axionmultiphysics import _core

ROOT = Path(__file__).resolve().parents[1]
MU0 = 1.25663706212e-6
JS, MUR = 2.0, 1e4
MS = JS / MU0
A_FK = MS / (MUR - 1.0)
H_ROWS = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1e3, 1e4, 1e5]

_g0spec = importlib.util.spec_from_file_location("g0_harness_material_report", ROOT / "tests" / "g0" / "g0.py")
g0 = importlib.util.module_from_spec(_g0spec)
_g0spec.loader.exec_module(g0)


def B_fk(H, Js=JS, mur=MUR):
    Ms = Js / MU0
    a = Ms / (mur - 1.0)
    return MU0 * (H + Ms * H / (a + H))


def table_rows(Js=0.8, mur=3e4):
    return [B_fk(h, Js, mur) for h in H_ROWS]


def falling_table():
    """The steel table with row 12's B lowered so that M falls by 3 times the default resolution (refused)."""
    B = table_rows(JS, MUR)
    res_M = 1e-3 * max(B) / MU0 + 1e-3 * max(H_ROWS)
    M11 = B[11] / MU0 - H_ROWS[11]
    B[12] = MU0 * (H_ROWS[12] + M11 - 3 * res_M)
    return {"law": "table", "H_A_m": H_ROWS, "B_T": B, "source": "generic steel with one bad row"}


DOC = {
    "schema": "axionmultiphysics.design/1", "name": "report_design",
    "materials": {
        "steel": {"kind": "iron", "bh": {"law": "froehlich_kennelly", "Js_T": JS, "mu_r_initial": MUR,
                                         "source": "generic soft steel (Froehlich 1881; Kennelly 1891)"}},
        "brauer_steel": {"kind": "iron", "bh": {"law": "brauer", "k1_m_H": 30.0, "k2_1_T2": 2.0, "k3_m_H": 120.0,
                                                "curve": "anhysteretic"}},
        "legacy_table": {"kind": "iron", "bh": "table", "B": table_rows()[1:], "H": H_ROWS[1:]},
        "glass": {"kind": "vacuum", "eps_r": 4.0},
    },
    "regions": [{"name": "core", "shape": {"rect": {"r": [0.0, 0.1], "z": [-0.05, 0.05]}}, "material": "steel"},
                {"name": "core2", "shape": {"rect": {"r": [0.2, 0.3], "z": [-0.05, 0.05]}}, "material": "brauer_steel"}],
}


def report(name, doc=DOC, B_T=None) -> dict:
    return axmp.Design(copy.deepcopy(doc)).material_report(name, B_T=B_T)


def _axmp():
    exe = g0.find_axmp()
    if exe is None:
        pytest.skip("the axmp executable was not found (AXMP_BIN, AXMP_EXE or a build directory)")
    return exe


def cli(tmp_path, *args, doc=DOC):
    p = tmp_path / "design.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    r = subprocess.run([_axmp(), "material", str(p), *args], capture_output=True, text=True, timeout=300)
    return r, p


# ---------------------------------------------------------------------------------------------- the report
def test_the_report_of_a_family():
    r = report("steel")
    assert r["material"] == "steel" and r["law"]["kind"] == "froehlich_kennelly" and r["law"]["form"] == "object", r["law"]
    assert r["law"]["isotropic"] is True and r["law"]["symmetric_tangent"] is True and r["law"]["range"]["B_max_T"] is None
    resolved = json.loads(_core.resolve(json.dumps(DOC)))["materials"]["steel"]
    assert r["mu_r_initial"] == resolved["mu_r"] == r["law"]["details"]["mu_r_initial"]
    assert r["J_saturation_T"] == pytest.approx(JS, rel=1e-15) and r["J_saturation_source"] == "parameter"
    assert r["checks"]["admissibility"] == {"result": "by_construction"}, r["checks"]
    assert r["continuation"] is None and r["resampling"] is None and r["mu_r_differential_spread"] is None
    assert r["curve"] == "unknown" and r["T_K"] is None and r["source"].startswith("generic soft steel")
    assert r["findings"] == []
    a = " ".join(r["assumptions"]).lower()
    assert len(r["assumptions"]) == 5 and "cool" in a and "stress" in a and "hysteresis" in a and "anhysteretic" in a, a


def test_the_sample_follows_its_rule_and_is_the_law():
    """B = 0 and B_k = B_ref 10^(-4 + 5 (k - 1)/400), B_ref = J_saturation_T for a law without a data end; H at each B
    is the law's (its residual against the closed form is at the inversion's stop, 4 eps); the secant and
    differential permeabilities are B/(mu0 H) and those of --at at the same B; the extremes are the sample's."""
    r = report("steel")
    s = r["sample"]
    assert s["B_ref_T"] == pytest.approx(JS, rel=1e-15) and "80 per decade" in s["rule"], s["rule"]
    B, H = s["B_T"], s["H_A_m"]
    assert len(B) == 402 and B[0] == 0.0 and H[0] == 0.0
    for k in range(1, 402):
        assert B[k] == pytest.approx(JS * 10 ** (-4 + 5 * (k - 1) / 400), rel=1e-15), k
        assert abs(B_fk(H[k]) - B[k]) <= 1e-14 * B[k], (k, B_fk(H[k]), B[k])
        assert s["mu_r_secant"][k] == pytest.approx(B[k] / (MU0 * H[k]), rel=1e-15)
        assert s["M_A_m"][k] == pytest.approx(B[k] / MU0 - H[k], rel=1e-13, abs=1e-9)
    assert s["mu_r_secant"][0] == r["mu_r_initial"] and s["extrapolated"] == [False] * 402
    ev = report("steel", B_T=B)["evaluated"]
    assert ev["H_A_m"] == H and ev["B_T"] == B
    for k in range(402):
        assert s["mu_r_differential"][k] == pytest.approx(1 / (MU0 * ev["dHdB_A_mT"][k]), rel=1e-15), k
    k = max(range(402), key=lambda i: s["mu_r_secant"][i])
    assert r["mu_r_max_secant"] == {"value": s["mu_r_secant"][k], "B_T": B[k]}, r["mu_r_max_secant"]
    k = max(range(402), key=lambda i: s["mu_r_differential"][i])
    assert r["mu_r_max_differential"] == {"value": s["mu_r_differential"][k], "B_T": B[k]}
    k = min(range(402), key=lambda i: s["mu_r_differential"][i])
    assert r["mu_r_min_differential"] == {"value": s["mu_r_differential"][k], "B_T": B[k]}
    assert r["mu_r_min_differential"]["value"] >= 1.0 - 1e-12


def test_the_report_states_the_cut_and_its_finding():
    r = report("brauer_steel")
    assert r["checks"]["admissibility"]["result"] == "enforced_by_cut", r["checks"]
    cut = r["law"]["details"]["cut"]["B_T"]
    assert r["checks"]["admissibility"]["cut_B_T"] == cut and r["J_saturation_source"] == "cut"
    assert [f["code"] for f in r["findings"]] == ["law.continued"], r["findings"]
    assert r["findings"][0]["where"] == "/materials/brauer_steel/bh" and r["findings"][0]["kind"] == "warning"
    assert r["curve"] == "anhysteretic" and len(r["assumptions"]) == 4, r["assumptions"]
    # beyond the cut the differential permeability is 1 (mu0)
    s = r["sample"]
    beyond = [k for k in range(402) if s["B_T"][k] > cut * 1.001]
    assert beyond and all(abs(s["mu_r_differential"][k] - 1.0) <= 1e-12 for k in beyond)


def test_a_temperature_mixture_states_its_interpolation_as_an_assumption():
    """Between the curves' temperatures the magnetization is interpolated linearly in T at fixed H: the report says
    so (a sixth assumption); a family at a member's temperature does not."""
    fam = {"law": "temperature", "at_T_K": 150.0, "curves": [
        {"law": "tanh", "T_K": 77.0, "Js_T": 1.8, "mu_r_initial": 5000.0},
        {"law": "langevin", "T_K": 293.0, "Js_T": 1.5, "mu_r_initial": 3000.0}]}
    doc = copy.deepcopy(DOC)
    doc["materials"]["cryo"] = {"kind": "iron", "bh": fam}
    a = report("cryo", doc)["assumptions"]
    assert len(a) == 6 and "interpolated linearly in temperature at fixed H" in a[5], a
    doc["materials"]["cryo"]["bh"]["at_T_K"] = 77.0
    assert not any("interpolated linearly" in x for x in report("cryo", doc)["assumptions"])


def test_the_report_of_the_legacy_laws():
    """The built-in iron (legacy knee) and a legacy table: form legacy, admissibility not checked, the scheme's text;
    the legacy table is compared with what the object form of the same rows gives (accepted, its mu_r within 2 % of the
    generating 3e4, and a large difference of H in the knee); the legacy cubic is less permeable than vacuum somewhere
    on the sample (its smallest differential relative permeability is below 1)."""
    k = report("iron")
    assert k["law"]["kind"] == "knee" and k["law"]["form"] == "legacy", k["law"]
    assert k["checks"]["admissibility"] == {"result": "not_checked"} and k["legacy"]["scheme"], k
    t = report("legacy_table")
    assert t["law"]["kind"] == "table" and t["law"]["form"] == "legacy", t["law"]
    of = t["legacy"]["object_form"]
    assert of["accepted"] is True and abs(of["mu_r_initial"] / 3e4 - 1) < 0.02, of
    assert of["largest_relative_difference_H"] > 0.05, of
    assert t["mu_r_min_differential"]["value"] < 1.0, t["mu_r_min_differential"]


def test_every_entry_point_gives_the_same_report(tmp_path, monkeypatch):
    from axionmultiphysics import bh

    a = report("steel", B_T=[0.5, 1.5])
    p = tmp_path / "d.json"
    p.write_text(json.dumps(DOC))
    assert bh.material_report(p, "steel", B_T=[0.5, 1.5]) == a
    assert bh.material_report(copy.deepcopy(DOC), "steel", B_T=[0.5, 1.5]) == a
    assert bh.material_report(axmp.Design(copy.deepcopy(DOC)), "steel", B_T=[0.5, 1.5]) == a
    r, _ = cli(tmp_path, "steel", "--json", "--at", "0.5,1.5")
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    assert json.loads(r.stdout) == a
    pytest.importorskip("mcp")
    from axionmultiphysics import mcp_server as ms

    names = {t.name for t in asyncio.run(ms.server.list_tools())}
    assert "material_report" in names
    monkeypatch.setattr(ms, "WORKSPACE", tmp_path)
    monkeypatch.setattr(ms, "DESIGNS", tmp_path / "designs")
    monkeypatch.setattr(ms, "RUNS", tmp_path / "runs")
    assert ms.put_design("rep", copy.deepcopy(DOC))["ok"]
    out = ms.material_report("rep", "steel", B_T=[0.5, 1.5])
    assert out["ok"] is True and out["report"] == a, out
    bad = ms.material_report("no_such_design", "steel")
    assert bad["ok"] is False, bad
    assert "material_report" in ms.GUIDE


# ---------------------------------------------------------------------------------------------- command line
def test_the_text_form(tmp_path):
    r, _ = cli(tmp_path, "steel")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "material steel: froehlich_kennelly law (object)", lines[0]
    mu = report("steel")["mu_r_initial"]
    assert f"  initial relative permeability: {mu:.6g}" in lines, lines
    assert any(l.startswith("  saturation polarization: 2 T (parameter)") for l in lines), lines
    assert "  data: every B (closed form)" in lines and "  assumptions:" in lines, lines


@pytest.mark.parametrize("args,status,word", [
    (["no_such_material"], 1, "unknown material"),
    (["glass"], 1, "law.not_applicable"),
    (["steel", "--at", "x"], 2, "usage"),
    (["steel", "--at"], 2, "usage"),
    (["steel", "--frobnicate"], 2, "usage"),
    ([], 2, "usage"),
])
def test_refusals_and_exit_statuses(tmp_path, args, status, word):
    r, _ = cli(tmp_path, *args)
    assert r.returncode == status, (r.returncode, r.stdout[-1000:], r.stderr[-1000:])
    assert word in (r.stdout + r.stderr), (r.stdout[-1000:], r.stderr[-1000:])


def test_the_usage_text_names_the_command(tmp_path):
    r = subprocess.run([_axmp()], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "axmp material design.json NAME [--json] [--at B,...] [--repair OUT]" in r.stderr, r.stderr


def test_a_model_document_is_refused(tmp_path):
    doc = json.loads((ROOT / "cpp" / "tests" / "data" / "model" / "busbar.json").read_text())
    r, _ = cli(tmp_path, "copper", doc=doc)
    assert r.returncode == 1, (r.stdout[-1000:], r.stderr[-1000:])


# ---------------------------------------------------------------------------------------------- --repair
def test_repair_writes_the_fitted_table_and_never_the_design(tmp_path):
    """A table refused for a fall of M beyond its resolution: the design is refused; --repair writes the isotonic fit
    as an M_A_m table, leaves the design file as it was, and the written table is accepted (checks passed) and is the
    law of "repair": "monotone_fit" bit for bit."""
    doc = copy.deepcopy(DOC)
    doc["materials"]["bad"] = {"kind": "iron", "bh": falling_table()}
    r, p = cli(tmp_path, "bad", "--json", doc=doc)
    assert r.returncode == 1 and "law.below_vacuum" in r.stdout, r.stdout[-1000:]
    before = p.read_bytes()
    out = tmp_path / "repaired.json"
    r = subprocess.run([_axmp(), "material", str(p), "bad", "--repair", str(out)], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, (r.stdout[-1000:], r.stderr[-1000:])
    msg = json.loads(r.stdout)
    assert msg["ok"] is True and msg["written"] == str(out) and msg["rows_changed"] >= 1 and msg["largest_change_A_m"] > 0
    assert p.read_bytes() == before
    t = json.loads(out.read_text())
    assert t["law"] == "table" and t["H_A_m"] == H_ROWS and "M_A_m" in t and "B_T" not in t, t
    assert "resolution" not in t and "repair" not in t and "monotone fit" in t["source"], t
    assert all(b >= a for a, b in zip(t["M_A_m"], t["M_A_m"][1:])), t["M_A_m"]
    fixed = copy.deepcopy(DOC)
    fixed["materials"]["bad"] = {"kind": "iron", "bh": t}
    rep = report("bad", fixed)
    assert rep["checks"]["below_vacuum"]["result"] == "passed", rep["checks"]
    inplace = copy.deepcopy(DOC)
    inplace["materials"]["bad"] = {"kind": "iron", "bh": dict(falling_table(), repair="monotone_fit")}
    B = [0.01 * k for k in range(1, 300)]
    assert report("bad", fixed, B_T=B)["evaluated"]["H_A_m"] == report("bad", inplace, B_T=B)["evaluated"]["H_A_m"]


def test_repair_applies_to_tables_only(tmp_path):
    r, p = cli(tmp_path, "steel", "--repair", str(tmp_path / "x.json"))
    assert r.returncode == 1 and "law.not_applicable" in r.stdout, r.stdout[-1000:]
    assert not (tmp_path / "x.json").exists()
