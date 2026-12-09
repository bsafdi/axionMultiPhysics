"""Solves with an object B-H table (docs/design_format.md, materials, ``"bh": {"law": "table", ...}``): the law is
evaluated with its continuation during the iteration and never stops it; what the converged state does with the
continuation is reported (``law.extrapolated``), and ``"out_of_range": "error"`` marks the results
``law_out_of_range`` (exit status 3) from the converged state only. Legacy tables never raise the finding. The
initial relative permeability of an object law is the one its consumers use.

The case: an axisymmetric pot core (a rectangular iron frame around an azimuthal winding, a closed magnetic circuit)
of the generic steel M = Ms H / (a + H) (Froehlich-Kennelly; Js = 2.0 T, initial relative permeability 1e4), tabulated
at 19 rows to 1e6 A/m (the converged field stays inside the table) or at 11 rows to 2e3 A/m (it does not). The
2D Newton solve starts from zero, so its first step is the linear solve at the initial permeability: about 470 T in
the core (measured on main with a legacy table: 468 T, against 2.1 T converged), more than 100 times the end of
either table, so every line-search trial of the first iteration evaluates the law far beyond its data. The 3D solve
starts from the linear solve itself.

References: the linear design with the law's initial permeability (overshoot); the final pass of the static
Newton solve (``static.nonlinear.regions``), whose counts the finding repeats; the same design with ``"saturation"`` (the solve of
``"error"`` must be the same solve, bit for bit). Needs the compiled core; the command-line test needs ``axmp``.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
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
SLOW = os.environ.get("AXMP_SLOW") == "1"

_g0spec = importlib.util.spec_from_file_location("g0_harness_bh_object", ROOT / "tests" / "g0" / "g0.py")
g0 = importlib.util.module_from_spec(_g0spec)
_g0spec.loader.exec_module(g0)



def law_findings(d: dict) -> list:
    """The findings other than the force post-processing's (forces.*: the pot's force layer is squeezed between the
    pot and its winding, one element there, which does not depend on the law)."""
    return [f for f in d.get("findings", []) if not f.get("code", "").startswith("forces.")]

def rows(H_max: float, n: int):
    H = [0.0] + [10 ** (k * math.log10(H_max) / (n - 1)) for k in range(n)]
    return H, [MU0 * (h + MS * h / (A_FK + h)) for h in H]


H_LONG, B_LONG = rows(1e6, 19)   # to 1e6 A/m: B_N = 3.256 T
H_SHORT, B_SHORT = rows(2e3, 11)  # to 2e3 A/m: B_N = 1.855 T


def obj(H, B, **kw):
    bh = {"law": "table", "H_A_m": H, "B_T": B}
    bh.update(kw)
    return {"kind": "iron", "bh": bh}


def pot(material: dict, name: str, NI: float = 3000.0, three_d: bool = False) -> dict:
    core = {"frame": {"r": [0.02, 0.10], "z": [-0.05, 0.05], "thickness": 0.01}}
    coil = {"rect": {"r": [0.035, 0.085], "z": [-0.03, 0.03]}}
    if three_d:
        regions = [{"name": "pot", "solid": {"revolve": {"profile": core}}, "material": "core"},
                   {"name": "coil", "solid": {"revolve": {"profile": coil}}, "material": "winding"}]
        mesh = {"order": 1, "size": 0.05, "surface_size": 0.015}
    else:
        regions = [{"name": "pot", "shape": core, "material": "core", "mesh_size": 0.004},
                   {"name": "coil", "shape": coil, "material": "winding"}]
        mesh = {"order": 2, "size": 0.02}
    d = {"schema": "axionmultiphysics.design/1", "name": name, "materials": {"core": material}, "regions": regions,
         "windings": [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": NI}], "mesh": mesh}
    if three_d:
        d["symmetry"] = "3d"
    return d


def solve(doc, **kw):
    return axmp.Design(copy.deepcopy(doc)).solve(**kw)


def untimed(x):
    """x without its wall-clock entries (keys "seconds", "timing", and those ending in "_seconds" or "_s")."""
    if isinstance(x, dict):
        return {k: untimed(v) for k, v in x.items()
                if not (k in ("seconds", "timing") or k.endswith("_seconds") or k.endswith("_s"))}
    if isinstance(x, list):
        return [untimed(v) for v in x]
    return x


def data_end(doc) -> float:
    return json.loads(_core.resolve(json.dumps(doc)))["materials"]["core"]["bh"]["B_data_max_T"]


def the(fs, code):
    found = [f for f in fs if f.get("code") == code]
    assert len(found) == 1, (code, fs)
    return found[0]


def nonlinear_record(d: dict) -> dict:
    return d["static"]["nonlinear"]


# ---------------------------------------------------------------------------------------------- 2D
def test_an_overshooting_start_converges_inside_the_table_and_marks_nothing():
    """out_of_range "error", converged field inside the table: converged, no mark, no finding, although the first
    iteration's trials evaluated the law more than 100 times beyond its data end."""
    doc = pot(obj(H_LONG, B_LONG, out_of_range="error"), "bh_pot_inside")
    BN = data_end(doc)
    lin = solve(pot({"kind": "linear", "mu_r": json.loads(_core.resolve(json.dumps(doc)))["materials"]["core"]["mu_r"]},
                    "bh_pot_linear"))
    assert lin.data["fields"]["by_region_T"]["pot"] > 100 * BN, (lin.data["fields"]["by_region_T"], BN)
    r = solve(doc)
    d = r.data
    s = d["static"]["poloidal"]["solver"]
    assert s["converged"] is True and s["history"][0]["step"] < 0.1, s["history"][:2]
    assert "status" not in d and r.status == "converged" and r.converged is True, d.get("status")
    assert not law_findings(d), d.get("findings")
    assert not any("law" in w for w in d["warnings"]), d["warnings"]
    assert d["fields"]["by_region_T"]["pot"] < BN, (d["fields"]["by_region_T"], BN)
    reg = nonlinear_record(d)["regions"]["pot"]
    assert reg["extrapolated_points"] == 0 and reg["B_max_T"] < BN, reg
    assert "reason" not in nonlinear_record(d), nonlinear_record(d)


def _beyond(out_of_range=None):
    kw = {} if out_of_range is None else {"out_of_range": out_of_range}
    return pot(obj(H_SHORT, B_SHORT, **kw), "bh_pot_beyond_" + (out_of_range or "default"))


# one thread: the two solves must be the same solve to the last bit (threaded assembly sums in varying order)
@pytest.fixture(scope="module")
def beyond_saturation():
    return solve(_beyond(), threads=1)


@pytest.fixture(scope="module")
def beyond_error():
    return solve(_beyond("error"), threads=1)


def test_the_continuation_used_at_the_converged_state_is_reported(beyond_saturation):
    """Default ("saturation"): converged and not marked; one law.extrapolated finding whose counts are those of the
    final pass; a coded warning line; the parse-time finding of the truncated table is there too."""
    r = beyond_saturation
    d = r.data
    assert d["static"]["poloidal"]["solver"]["converged"] is True
    assert "status" not in d and r.status == "converged", d.get("status")
    fs = law_findings(d)
    assert sorted(f["code"] for f in fs) == ["law.ends_before_saturation", "law.extrapolated"], fs
    f = the(fs, "law.extrapolated")
    assert f["kind"] == "warning" and f["where"] == "/materials/core/bh", f
    det = f["details"]
    reg = nonlinear_record(d)["regions"]["pot"]
    BN = data_end(_beyond())
    assert det["material"] == "core" and det["problem"] == "poloidal" and det["regions"] == ["pot"], det
    assert det["points"] == reg["extrapolated_points"] > 0, (det, reg)
    assert det["B_max_T"] == reg["B_max_T"] > BN and det["B_data_max_T"] == BN, (det, reg, BN)
    assert det["out_of_range"] == "saturation", det
    assert sum(1 for w in d["warnings"] if w.startswith("law.extrapolated: ")) == 1, d["warnings"]


def test_out_of_range_error_marks_the_converged_results(beyond_saturation, beyond_error):
    """"error": the same solve, bit for bit, marked law_out_of_range (the marks of a
    solve that did not converge cleanly), with the same finding."""
    a, b = beyond_saturation.data, beyond_error.data
    assert b["status"] == "law_out_of_range" and beyond_error.status == "law_out_of_range", b.get("status")
    assert beyond_error.converged is False and beyond_error.reason == "law_out_of_range"
    rec = nonlinear_record(b)
    assert rec["converged"] is True and rec["reason"] == "law_out_of_range", rec
    assert "law_out_of_range" in b["warnings"][0] and "core" in b["warnings"][0], b["warnings"][0]
    fb = the(b["findings"], "law.extrapolated")
    fa = the(a["findings"], "law.extrapolated")
    assert fb["details"] == dict(fa["details"], out_of_range="error"), (fb["details"], fa["details"])
    unmarked = {k: v for k, v in b["fields"].items() if k != "status"}  # the mark of the section
    assert a["fields"] == unmarked, "the solve of 'error' is the solve of 'saturation'"
    assert untimed(a["static"]["poloidal"]["solver"]["history"]) == untimed(b["static"]["poloidal"]["solver"]["history"])
    for section in ("fields", "forces"):
        if isinstance(b.get(section), dict) and b[section]:
            assert b[section].get("status") == "law_out_of_range", (section, b[section].get("status"))


def test_legacy_tables_never_report_the_continuation():
    """The same rows as a legacy string table: the converged field is beyond its last point too (its finite data end
    is counted by the final pass), but no finding, no coded warning, no mark: an existing design gains no output (design note 9.1)."""
    doc = pot({"kind": "iron", "bh": "table", "B": B_SHORT[1:], "H": H_SHORT[1:]}, "bh_pot_legacy")
    d = solve(doc).data
    assert nonlinear_record(d)["regions"]["pot"]["extrapolated_points"] > 0, nonlinear_record(d)["regions"]
    assert not law_findings(d) and "status" not in d, (d.get("findings"), d.get("status"))
    assert not any(w.startswith("law.") for w in d["warnings"]), d["warnings"]


@pytest.mark.parametrize("out_of_range", ["saturation", "error"])
def test_with_a_background_the_extrapolation_is_one_line_of_warnings(out_of_range):
    """A uniform background on an iron sphere whose object table ends below the interior field: the stored energy is
    undefined, so every finding is also a line of `warnings`; the law's line must be there once, not twice."""
    case = json.loads((ROOT / "tests" / "data" / "background_nonlinear_axi" / "sphere_uniform.json").read_text())
    doc = case["design"]
    doc["materials"]["obj"] = {"kind": "iron", "bh": {"law": "table", "H_A_m": H_SHORT, "B_T": B_SHORT, "out_of_range": out_of_range}}
    doc["regions"][0]["material"] = "obj"
    doc["background"]["Bz"] = 2.5
    doc["mesh"]["order"] = 1
    d = solve(doc, threads=1).data
    lines = [w for w in d["warnings"] if w.startswith("law.extrapolated: ")]
    assert len(lines) == 1, d["warnings"]
    assert len([f for f in d["findings"] if f["code"] == "law.extrapolated"]) == 1, d["findings"]
    assert (d.get("status") == "law_out_of_range") == (out_of_range == "error"), d.get("status")


def _axmp():
    exe = g0.find_axmp()
    if exe is None:
        pytest.skip("the axmp executable was not found (AXMP_BIN, AXMP_EXE or a build directory)")
    return exe


@pytest.mark.parametrize("which,status", [("inside", 0), ("beyond", 3)])
def test_the_command_line_exit_status(which, status, tmp_path):
    doc = pot(obj(H_LONG, B_LONG, out_of_range="error"), "bh_cli_inside") if which == "inside" else _beyond("error")
    p = tmp_path / "design.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    out = tmp_path / "out"
    r = subprocess.run([_axmp(), "solve", str(p), "-o", str(out)], capture_output=True, text=True, timeout=900)
    assert r.returncode == status, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    res = json.loads((out / "results.json").read_text())
    assert res.get("status", "converged") == ("converged" if status == 0 else "law_out_of_range"), res.get("status")


def test_the_critical_state_analysis_uses_the_laws_initial_permeability():
    """A consumer of Material::mu_r: the critical-state analysis linearizes iron at mu_r. The G0 design with its knee
    iron replaced by an object table, against the same design with a knee law of the object law's initial mu_r: the
    critical-state results are the same (the static solves differ: different laws)."""
    base = json.loads((ROOT / "tests" / "g0" / "designs" / "hts_iron_axi.json").read_text())
    H, B = rows(1e5, 16)
    with_obj = copy.deepcopy(base)
    with_obj["materials"]["soft_iron"] = obj(H, B)
    mu_r = json.loads(_core.resolve(json.dumps(with_obj)))["materials"]["soft_iron"]["mu_r"]
    assert abs(mu_r / MUR - 1) < 0.02, mu_r
    with_knee = copy.deepcopy(base)
    with_knee["materials"]["soft_iron"] = {"kind": "iron", "bh": "knee", "mu_r": mu_r, "B_sat": 1.5}
    a, b = untimed(solve(with_obj, threads=1).data["hts"]), untimed(solve(with_knee, threads=1).data["hts"])
    assert a == b, "the critical-state analysis sees the object law's initial permeability"
    # and not the legacy default of 1000
    with_1000 = copy.deepcopy(with_knee)
    with_1000["materials"]["soft_iron"]["mu_r"] = 1000.0
    assert untimed(solve(with_1000, threads=1).data["hts"]) != a


@pytest.mark.parametrize("which", ["inside", "beyond"])
def test_the_static_toroidal_field_reports_the_continuation(which):
    """Iron in a static toroidal field: G0's toroidal entry without its flux-holding sheath and pickup, its knee block
    replaced by the steel table with "error". The field is then fixed by the winding, H = NI/(2 pi r), 7e3 to 1.4e4
    A/m in the block, and the secant iteration of the law ends after one pass (with the sheath, the field stays near
    1.1 T and the iteration with this permeable law stops at its cap: measured on the stub). The table to 1e6 A/m holds
    the field (2.00 T): no mark. The table to 2e3 A/m does not (1.92 T against 1.855 T): a law.extrapolated finding of
    problem "toroidal" and the mark law_out_of_range on the toroidal record."""
    base = json.loads((ROOT / "tests" / "g0" / "designs" / "iron_toroidal_axi.json").read_text())
    doc = {k: v for k, v in base.items() if k not in ("superconductors", "pickup")}
    doc["name"] = "bh_toroidal_" + which
    doc["regions"] = [r for r in base["regions"] if r["name"] != "sheath"]
    doc["mesh"] = {"order": 2, "size": 0.05}
    H, B = (H_LONG, B_LONG) if which == "inside" else (H_SHORT, B_SHORT)
    doc["materials"]["soft_iron"] = obj(H, B, out_of_range="error")
    r = solve(doc)
    d = r.data
    tor = d["static"]["toroidal"]["solver"]
    assert tor["iron_secant_iterations"] == 1, tor
    if which == "inside":
        assert "status" not in d and not [f for f in d.get("findings", []) if f["code"] == "law.extrapolated"], d.get("findings")
        assert "reason" not in tor, tor
    else:
        assert d["status"] == "law_out_of_range" and tor["reason"] == "law_out_of_range", (d.get("status"), tor)
        f = the(d["findings"], "law.extrapolated")
        det = f["details"]
        assert det["problem"] == "toroidal" and det["regions"] == ["block"] and det["points"] > 0, det
        BN = json.loads(_core.resolve(json.dumps(doc)))["materials"]["soft_iron"]["bh"]["B_data_max_T"]
        assert det["B_data_max_T"] == BN and det["B_max_T"] > BN, (det, BN)
        assert "law_out_of_range" in d["warnings"][0] and "soft_iron" in d["warnings"][0], d["warnings"][0]


# ---------------------------------------------------------------------------------------------- 3D
@pytest.mark.skipif(not SLOW, reason="AXMP_SLOW=1: two 3D Newton solves of about 90 s each")
@pytest.mark.parametrize("which", ["inside", "beyond"])
def test_3d_overshooting_start_and_out_of_range_error(which):
    """3D starts from the linear solve at the initial permeability (hundreds of tesla in the core): converged either
    way; "error" marks only the design whose converged field leaves the table."""
    if which == "inside":
        doc = pot(obj(H_LONG, B_LONG, out_of_range="error"), "bh_pot3d_inside", three_d=True)
    else:
        doc = pot(obj(H_SHORT, B_SHORT, out_of_range="error"), "bh_pot3d_beyond", three_d=True)
    r = solve(doc)
    d = r.data
    rec = nonlinear_record(d)
    assert rec["converged"] is True, rec
    if which == "inside":
        assert "status" not in d and "findings" not in d, (d.get("status"), d.get("findings"))
        assert rec["regions"]["pot"]["extrapolated_points"] == 0, rec["regions"]
    else:
        assert d["status"] == "law_out_of_range" and rec["reason"] == "law_out_of_range", (d.get("status"), rec)
        f = the(d["findings"], "law.extrapolated")
        assert f["details"]["problem"] == "3d" and f["details"]["points"] == rec["regions"]["pot"]["extrapolated_points"] > 0
        assert f["details"]["B_max_T"] == rec["regions"]["pot"]["B_max_T"], (f["details"], rec["regions"])


@pytest.mark.skipif(not SLOW, reason="AXMP_SLOW=1: two ranks")
def test_3d_out_of_range_error_on_two_ranks():
    """The decision is taken from counts reduced over ranks: every rank exits 3, and the results are those of one
    rank (counts and largest |B| of the finding)."""
    doc = pot(obj(H_SHORT, B_SHORT, out_of_range="error"), "bh_pot3d_ranks", three_d=True)
    one = solve(doc).data
    two = axmp.Design(copy.deepcopy(doc)).solve(mpi_ranks=2).data
    assert two["status"] == "law_out_of_range", two.get("status")
    f1, f2 = the(one["findings"], "law.extrapolated"), the(two["findings"], "law.extrapolated")
    assert f2["details"]["points"] == f1["details"]["points"], (f1["details"], f2["details"])
    assert abs(f2["details"]["B_max_T"] / f1["details"]["B_max_T"] - 1) < 1e-6, (f1["details"], f2["details"])
