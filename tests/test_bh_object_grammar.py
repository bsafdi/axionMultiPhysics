"""The object form of a material's B-H law, ``"bh": {"law": "table", ...}`` (docs/design_format.md, materials): its
grammar, the checks of its rows with their codes, JSON pointers and rows, the initial permeability it defines, the
``bh`` summary of ``resolve``, the JSON Schema, and the same behaviour through a model document. No solve here
(tests/test_bh_object_solve.py solves).

References, independent of the implementation:
* the expected rows of each check are computed here from the definitions (the magnetization M = B/mu0 - H of a row,
  its fall below the running maximum, the resolution 1e-3 of a column's largest value);
* the numbers of the law (H*, the initial permeability, the continuation) come from tests/reference/
  bh_object_table_reference.py (scipy), whose output cpp/tests/data/bh_object_table_reference.json is checked here to
  be current; the C++ test cpp/tests/test_bh_object_table.cpp compares the law with it;
* the generating curve of the tables is the Froehlich-Kennelly law M = Ms H / (a + H) (Froehlich 1881, Kennelly 1891),
  Js = mu0 Ms = 2.0 T, initial relative permeability 1e4: a generic soft steel.

This file needs the compiled core (``_core``).
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import jsonschema
import pytest

import axionmultiphysics as axmp
from axionmultiphysics import _core

ROOT = Path(__file__).resolve().parents[1]
MU0 = 1.25663706212e-6  # H/m, cpp/include/axionmultiphysics/units.hpp
JS, MUR = 2.0, 1e4
MS = JS / MU0
A_FK = MS / (MUR - 1.0)
H_ROWS = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1e3, 1e4, 1e5]
NEW_CODES = {
    "law.not_monotone": (["error"], ["model", "em"]),
    "law.below_vacuum": (["error", "warning"], ["model", "em"]),
    "law.units_suspect": (["warning"], ["model", "em"]),
    "law.ends_before_saturation": (["warning"], ["model", "em"]),
    "law.initial_slope_mismatch": (["error"], ["model", "em"]),
    "law.initial_slope_undetermined": (["warning"], ["model", "em"]),
    "law.not_applicable": (["error"], ["model", "em"]),
    "law.extrapolated": (["warning"], ["em"]),
}
WIDENED_CODES = ["law.unknown_kind", "law.unknown_option", "law.table_invalid"]


def M_of(H: float) -> float:
    return MS * H / (A_FK + H)


def B_rows(H=H_ROWS):
    return [MU0 * (h + M_of(h)) for h in H]


def table(**kw) -> dict:
    bh = {"law": "table", "H_A_m": list(H_ROWS), "B_T": B_rows()}
    bh.update(kw)
    return bh


def design(bh, **material) -> dict:
    mat = {"kind": "iron", "bh": bh}
    mat.update(material)
    return {"schema": "axionmultiphysics.design/1", "name": "bh_object",
            "materials": {"steel": mat},
            "regions": [{"name": "core", "shape": {"rect": {"r": [0.0, 0.1], "z": [-0.05, 0.05]}}, "material": "steel"}]}


def refused(doc) -> axmp.AxionMultiPhysicsError:
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(copy.deepcopy(doc)).validate()
    return e.value


def resolved_material(doc) -> dict:
    return json.loads(_core.resolve(json.dumps(doc)))["materials"]["steel"]


def findings(doc) -> list[dict]:
    return axmp.Design(copy.deepcopy(doc)).validate().get("findings", [])


def drops(H, B, res_M):
    """Rows (indices of the user's arrays) whose M = B/mu0 - H falls below the running maximum by more than res_M."""
    M = [b / MU0 - h for h, b in zip(H, B)]
    run, out = -math.inf, []
    for j, m in enumerate(M):
        if run - m > res_M:
            out.append(j)
        run = max(run, m)
    return out


def res_M_default(H, B):
    return 1e-3 * max(abs(b) for b in B) / MU0 + 1e-3 * max(abs(h) for h in H)


# ---------------------------------------------------------------------------------------------- accepted forms
@pytest.mark.parametrize("column", ["B_T", "M_A_m", "J_T"])
def test_the_three_input_forms_are_accepted_and_define_mu_r(column):
    """One curve in each form: accepted with no finding; ``resolve`` gains ``bh`` with the law's summary; the material's
    mu_r is the law's initial relative permeability (within 2 % of the generating curve's 1e4: section 5.1 of the
    design detail measured <= 2 % for adequately sampled curves)."""
    H = H_ROWS[1:] if column != "B_T" else H_ROWS
    vals = {"B_T": [MU0 * (h + M_of(h)) for h in H], "M_A_m": [M_of(h) for h in H], "J_T": [MU0 * M_of(h) for h in H]}
    doc = design({"law": "table", "H_A_m": H, column: vals[column]})
    v = axmp.Design(copy.deepcopy(doc)).validate()
    assert v["ok"] is True and "findings" not in v, v
    m = resolved_material(doc)
    bh = m["bh"]
    assert bh["law"] == "table" and bh["form"] == "object" and bh["input"] == column, bh
    assert bh["interpolation"] == "monotone_cubic" and bh["out_of_range"] == "saturation", bh
    assert bh["origin_added"] is (column != "B_T"), bh
    assert m["mu_r"] == bh["mu_r_initial"], (m["mu_r"], bh["mu_r_initial"])
    assert abs(m["mu_r"] / MUR - 1.0) < 0.02, m["mu_r"]
    assert abs(bh["B_data_max_T"] - MU0 * (1e5 + M_of(1e5))) <= 1e-12, bh["B_data_max_T"]
    assert bh["H_data_max_A_m"] == 1e5
    assert bh["resampling"]["bound"] == 1e-8 and bh["resampling"]["max_deviation"] <= 1e-8, bh["resampling"]
    assert bh["checks"]["below_vacuum"]["result"] == "passed", bh["checks"]
    assert bh["continuation"]["kind"] == "saturation" and bh["continuation"]["J_continued_T"] > 0, bh["continuation"]
    assert bh["curve"] == "unknown" and bh["T_K"] is None and bh["source"] == "", bh


def test_T_K_is_metadata_only():
    """T_K is the temperature at which the data were taken: it changes nothing of the law (mu_r bit for bit, the whole
    summary but T_K itself) and has no default."""
    a = resolved_material(design(table()))
    b = resolved_material(design(table(T_K=77.0)))
    assert a["mu_r"] == b["mu_r"], (a["mu_r"], b["mu_r"])
    assert {k: v for k, v in a["bh"].items() if k != "T_K"} == {k: v for k, v in b["bh"].items() if k != "T_K"}
    assert a["bh"]["T_K"] is None and b["bh"]["T_K"] == 77.0


def test_the_stated_keys_are_stored_and_reported():
    doc = design(table(curve="anhysteretic", T_K=4.2, source="Froehlich-Kennelly law, Js 2 T, mu_r 1e4",
                       out_of_range="error", resolution={"B_T": 2e-3, "H_A_m": 1.0}))
    bh = resolved_material(doc)["bh"]
    assert bh["curve"] == "anhysteretic" and bh["T_K"] == 4.2 and bh["source"].startswith("Froehlich"), bh
    assert bh["out_of_range"] == "error", bh
    assert abs(bh["checks"]["below_vacuum"]["resolution_A_m"] - (2e-3 / MU0 + 1.0)) <= 1e-9, bh["checks"]


@pytest.mark.parametrize("given", [True, False], ids=["Ms_given", "Ms_fitted"])
def test_approach_to_saturation_is_accepted_and_reported(given):
    """The table of the reference's tail cases (14 rows to 2e4 A/m, where the fit of Ms is admissible; with the
    13-row table to 1e5 A/m the fitted a is negative and the table is refused, see the corpus)."""
    H = [0.0] + [10 ** (k * math.log10(2e4) / 13) for k in range(14)]
    kw = {"out_of_range": "approach_to_saturation", "H_A_m": H, "B_T": B_rows(H)}
    if given:
        kw["Ms_A_m"] = MS
    bh = resolved_material(design(table(**kw)))["bh"]
    c = bh["continuation"]
    assert c["kind"] == "approach_to_saturation" and c["Ms_source"] == ("given" if given else "fitted"), c
    assert c["a_A_m"] >= 0.0 and c["Ms_A_m"] > M_of(2e4), c
    if given:
        assert c["Ms_A_m"] == MS


def test_the_13_row_table_fits_its_tail():
    """The last slope by the exponential-approach rule: the 13-row steel table to 1e5 A/m fits Ms within 0.1 % of the
    generating curve's (the reference: 2.0003 T against 2.0 T; the three-point end rule clipped the slope to zero and
    refused this fit)."""
    c = resolved_material(design(table(out_of_range="approach_to_saturation")))["bh"]["continuation"]
    assert c["Ms_source"] == "fitted" and c["a_A_m"] >= 0.0 and abs(c["Ms_A_m"] / MS - 1.0) < 1e-3, c


def test_an_inadmissible_fitted_tail_is_refused():
    """A curve with an exponential approach (tanh, rows to 640 A/m) has no admissible fit of M = Ms (1 - a/H - b/H^2)
    through its last rows (the reference: Ms below the last row's M and a < 0)."""
    H = [0.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0]
    bh = {"law": "table", "H_A_m": H, "M_A_m": [1.2e6 * math.tanh(h / 120.0) for h in H], "out_of_range": "approach_to_saturation"}
    e = refused(design(bh))
    assert e.code == "law.table_invalid" and e.where == "/materials/steel/bh/out_of_range", (e.code, e.where, str(e))
    assert "Ms_A_m" in str(e) and e.details["a_A_m"] < 0, (str(e), e.details)


def test_a_given_Ms_below_the_monotone_limit_is_refused():
    """A table whose last secant is larger than the one before (not saturating), with Ms below the limit 2u >= v of the
    matched tail (1.5417e6 A/m here; the fit itself is admissible, Ms 1.709e6 A/m)."""
    bh = {"law": "table", "H_A_m": [1.0, 10.0, 100.0, 1000.0, 1e4], "M_A_m": [1e5, 5e5, 9e5, 9.5e5, 1.4e6],
          "out_of_range": "approach_to_saturation"}
    assert resolved_material(design(bh))["bh"]["continuation"]["Ms_source"] == "fitted"
    e = refused(design(dict(bh, Ms_A_m=1.45e6)))
    assert e.code == "law.table_invalid" and e.where == "/materials/steel/bh/Ms_A_m", (e.code, e.where, str(e))
    assert e.details["a_A_m"] < 0, e.details


def test_mu_r_beside_an_object_law_is_checked_and_replaced():
    ok = resolved_material(design(table(), mu_r=1.05e4))
    assert ok["mu_r"] == ok["bh"]["mu_r_initial"] and ok["mu_r"] != 1.05e4, ok["mu_r"]
    e = refused(design(table(), mu_r=3000))
    assert e.code == "law.initial_slope_mismatch" and e.where == "/materials/steel/mu_r", (e.code, e.where, str(e))
    d = e.details
    assert d["mu_r"] == 3000 and abs(d["mu_r_initial"] / MUR - 1) < 0.02 and d["tolerance"] == 0.1, d
    assert abs(d["relative_difference"] - abs(3000 / d["mu_r_initial"] - 1)) < 1e-12, d
    assert "never used" in e.hint, e.hint


# ---------------------------------------------------------------------------------------------- the refusals
def _swap(lst, i, j):
    lst = list(lst)
    lst[i], lst[j] = lst[j], lst[i]
    return lst


def _cases():
    B = B_rows()
    H_dup = list(H_ROWS)
    H_dup[5] = H_dup[4]
    H_dup = _swap(H_dup, 9, 10)
    J_as_B = [MU0 * M_of(h) for h in H_ROWS]  # a polarization column given as B_T
    vac = [MU0 * h for h in H_ROWS]
    P = "/materials/steel"
    return [
        # id, bh, material keys, code, where, details subset, words in the text (message + hint)
        ("H_not_increasing", table(H_A_m=H_dup), {}, "law.not_monotone", f"{P}/bh/H_A_m", {"column": "H_A_m", "rows": [5, 10]}, []),
        ("B_decreasing", table(B_T=_swap(B, 8, 9)), {}, "law.not_monotone", f"{P}/bh/B_T", {"column": "B_T", "rows": [9]}, []),
        ("J_given_as_B", table(B_T=J_as_B), {}, "law.below_vacuum", f"{P}/bh",
         {"rows": drops(H_ROWS, J_as_B, res_M_default(H_ROWS, J_as_B))}, ["J_T", "79.5775", "resolution", "monotone_fit"]),
        ("remanent_origin", table(B_T=[0.01] + B[1:]), {}, "law.table_invalid", f"{P}/bh/B_T/0", {}, ["origin"]),
        ("negative_H", table(H_A_m=[-1.0] + H_ROWS[1:]), {}, "law.table_invalid", f"{P}/bh/H_A_m/0", {}, []),
        ("lengths_differ", table(B_T=B[:-1]), {}, "law.table_invalid", f"{P}/bh/B_T", {}, []),
        ("too_few_rows", {"law": "table", "H_A_m": [0.0, 10.0], "B_T": [0.0, 0.1]}, {}, "law.table_invalid", f"{P}/bh/H_A_m", {}, []),
        ("two_columns", table(J_T=J_as_B), {}, "law.table_invalid", f"{P}/bh", {}, ["B_T", "J_T"]),
        ("no_column", {"law": "table", "H_A_m": H_ROWS}, {}, "law.table_invalid", f"{P}/bh", {}, ["B_T", "M_A_m", "J_T"]),
        ("no_magnetization", table(B_T=vac), {}, "law.table_invalid", f"{P}/bh/B_T", {}, ["magnetization"]),
        ("unknown_law", table(law="no_such_law"), {}, "law.unknown_kind", f"{P}/bh/law",
         {"law": "no_such_law", "valid": ["table", "langevin", "brillouin", "tanh", "froehlich_kennelly", "arctan", "brauer",
                                          "marrocco", "smooth_knee", "knee", "expression", "temperature", "effective",
                                          "plugin"]}, []),
        ("interpolation_linear", table(interpolation="linear"), {}, "law.unknown_option", f"{P}/bh/interpolation", {}, ["linear"]),
        ("clamp", table(out_of_range="clamp"), {}, "law.unknown_option", f"{P}/bh/out_of_range", {}, ["clamp", "tangent"]),
        ("out_of_range_unknown", table(out_of_range="extrapolate"), {}, "law.unknown_option", f"{P}/bh/out_of_range", {}, ["extrapolate"]),
        ("repair_unknown", table(repair="smooth"), {}, "law.unknown_option", f"{P}/bh/repair", {}, ["smooth"]),
        ("curve_unknown", table(curve="virgin"), {}, "law.unknown_option", f"{P}/bh/curve", {}, ["virgin"]),
        ("Ms_without_tail", table(Ms_A_m=MS), {}, "law.not_applicable", f"{P}/bh/Ms_A_m", {}, ["approach_to_saturation"]),
        ("Ms_below_data", table(out_of_range="approach_to_saturation", Ms_A_m=1.0e6), {}, "law.table_invalid", f"{P}/bh/Ms_A_m", {}, []),
        ("tail_not_monotone", {"law": "table", "H_A_m": H_ROWS[:9], "B_T": B[:9], "out_of_range": "approach_to_saturation",
                               "Ms_A_m": 9.0e5}, {}, "law.table_invalid", f"{P}/bh/Ms_A_m", {}, []),
        ("resolution_unknown_column", table(resolution={"B": 1e-3}), {}, "law.table_invalid", f"{P}/bh/resolution/B", {}, []),
        ("resolution_negative", table(resolution={"B_T": -1e-3}), {}, "law.table_invalid", f"{P}/bh/resolution/B_T", {}, []),
        ("object_on_linear", table(), {"kind": "linear"}, "law.not_applicable", f"{P}/bh", {}, ["iron"]),
        ("legacy_B_beside_object", table(), {"B": [0.5, 1.0, 1.5]}, "law.not_applicable", f"{P}/B", {}, []),
        ("legacy_B_sat_beside_object", table(), {"B_sat": 2.0}, "law.not_applicable", f"{P}/B_sat", {}, []),
    ]


CASES = _cases()


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_a_bad_table_is_refused_with_its_code_pointer_and_rows(case):
    _, bh, extra, code, where, details, words = case
    e = refused(design(bh, **extra))
    assert e.code == code and e.where == where, (e.code, e.where, str(e))
    for k, v in details.items():
        assert e.details.get(k) == v, (k, e.details)
    text = str(e)
    for w in words:
        assert w in text, (w, text)


def test_a_remanent_origin_is_named_before_the_rows_that_follow_it():
    """B = 0.5 T at H = 0 with lower B after it: the cause is the origin, not the order of the rows."""
    B = [0.5, 0.3] + B_rows()[2:]
    e = refused(design(table(B_T=B)))
    assert e.code == "law.table_invalid" and e.where == "/materials/steel/bh/B_T/0" and "remanence" in str(e), (e.code, e.where, str(e))


def test_a_noisy_B_column_names_its_remedies_and_repair_reaches_it():
    """Noise in a B column larger than its resolution is refused with the resolution that accepts it and the
    remedies; with "repair" the check of M decides and the table is fitted."""
    H = [0.0] + [10 ** (k * 5.0 / 59) for k in range(60)]
    B = B_rows(H)
    for k in range(2, len(B), 2):
        B[k] -= 4e-3 * 3  # every other row 12 mT low: B falls by more than the default resolution
    e = refused(design(table(H_A_m=H, B_T=B)))
    assert e.code == "law.not_monotone" and e.where == "/materials/steel/bh/B_T", (e.code, e.where)
    r = e.details["resolution_needed"]["B_T"]
    assert r > 0 and "resolution" in e.hint and "repair" in e.hint and "monotone_fit" in e.hint, e.hint
    ok = resolved_material(design(table(H_A_m=H, B_T=B, repair="monotone_fit")))["bh"]["checks"]["below_vacuum"]
    assert ok["result"] == "repaired", ok


def test_the_corpus_rows_are_the_definitions_rows():
    """Guards the corpus itself: the J-as-B table falls below vacuum at exactly its last row, by far more than the
    resolution (so the case is not near the threshold)."""
    J_as_B = [MU0 * M_of(h) for h in H_ROWS]
    res = res_M_default(H_ROWS, J_as_B)
    assert drops(H_ROWS, J_as_B, res) == [12]
    M = [b / MU0 - h for h, b in zip(H_ROWS, J_as_B)]
    assert max(M[:12]) - M[12] > 20 * res


@pytest.mark.parametrize("missing,text", [("law", "missing required field 'law'"), ("H_A_m", "missing required field 'H_A_m'")])
def test_generic_errors_keep_the_parsers_texts(missing, text):
    bh = table()
    del bh[missing]
    e = refused(design(bh))
    assert e.where == "/materials/steel/bh" and text in str(e), (e.where, str(e))


def test_an_unknown_key_lists_the_allowed_keys():
    e = refused(design(table(range={"B_mag": [0, 2]})))
    assert e.where == "/materials/steel/bh" and "unknown field 'range'" in str(e), str(e)
    for k in ("H_A_m", "B_T", "M_A_m", "J_T", "resolution", "repair", "curve", "interpolation", "out_of_range",
              "Ms_A_m", "T_K", "source", "law"):
        assert k in str(e), (k, str(e))


# ---------------------------------------------------------------------------------------------- warnings
def _finding(fs, code):
    found = [f for f in fs if f.get("code") == code]
    assert len(found) == 1, (code, fs)
    return found[0]


@pytest.mark.parametrize("unit,scale_H,scale_B,exceeded", [
    ("B_in_gauss", 1.0, 1e4, {"J_max_T", "mu_r_initial"}),
    ("B_in_mT", 1.0, 1e3, {"J_max_T", "mu_r_initial"}),
    ("H_in_kA_per_m", 1e-3, 1.0, {"mu_r_initial"}),
])
def test_unit_errors_are_suspected(unit, scale_H, scale_B, exceeded):
    doc = design(table(H_A_m=[h * scale_H for h in H_ROWS], B_T=[b * scale_B for b in B_rows()]))
    fs = findings(doc)
    f = _finding(fs, "law.units_suspect")
    assert f["kind"] == "warning" and f["where"] == "/materials/steel/bh", f
    assert set(f["details"]["exceeded"]) == exceeded, f["details"]
    assert f["details"]["limits"] == {"mu_r_initial": 2e6, "J_max_T": 4.0}, f["details"]
    assert "79.5775" in f["hint"] and "1e-4" in f["hint"], f["hint"]
    assert "plausibility limit" in f["error"], f["error"]
    # each of these tables also ends in its knee once rescaled (the last row's differential permeability > 10)
    assert {x["code"] for x in fs} == {"law.units_suspect", "law.ends_before_saturation"}, fs


def test_a_tail_saturation_above_the_limit_is_suspected():
    """The 4 T limit applies to mu0 Ms of the approach-to-saturation tail as well as to the last row."""
    f = _finding(findings(design(table(out_of_range="approach_to_saturation", Ms_A_m=4.5 / MU0))), "law.units_suspect")
    assert f["details"]["exceeded"] == ["J_saturation_T"] and abs(f["details"]["J_saturation_T"] - 4.5) < 1e-12, f["details"]
    assert "plausibility limit" in f["error"] and "anhysteretic" in f["hint"], f


def test_a_truncated_table_ends_before_saturation():
    H = H_ROWS[:9]  # to 200 A/m, where the generating curve's differential relative permeability is about 1.96e3
    fs = findings(design({"law": "table", "H_A_m": H, "B_T": B_rows(H)}))
    f = _finding(fs, "law.ends_before_saturation")
    assert f["kind"] == "warning" and f["where"] == "/materials/steel/bh", f
    d = f["details"]
    assert d["limits"] == {"mu_r_differential_last": 10, "log_slope_last": 0.05}, d
    assert d["mu_r_differential_last"] > 100 and d["log_slope_last"] > 0.4, d
    assert set(d["exceeded"]) == {"mu_r_differential_last", "log_slope_last"}, d
    assert d["out_of_range"] == "saturation" and d["J_continued_T"] > 0, d
    assert [x["code"] for x in fs] == ["law.ends_before_saturation"], fs


def test_the_steel_table_has_no_warning():
    assert findings(design(table())) == []


def test_a_low_permeability_table_ends_before_saturation():
    """A core material of initial permeability 60 (Js 1 T) tabulated to 4e4 A/m stops at 75 % of saturation, where its
    differential permeability is only 4.9: the relative test d ln M / d ln H > 0.05 finds it (reference 0.26)."""
    M60 = lambda h: (1.0 / MU0) * h / ((1.0 / MU0) / 59.0 + h)  # noqa: E731
    H = [0.0] + [10 ** (math.log10(40.0) + k * 3.0 / 12) for k in range(13)]
    f = _finding(findings(design({"law": "table", "H_A_m": H, "B_T": [MU0 * (h + M60(h)) for h in H]})),
                 "law.ends_before_saturation")
    d = f["details"]
    assert d["exceeded"] == ["log_slope_last"] and d["mu_r_differential_last"] < 10 and d["log_slope_last"] > 0.2, d


def _threshold_onset():
    H = [0.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 1e3, 1e4]
    return {"law": "table", "H_A_m": H, "M_A_m": [1.2e6 * math.tanh((50.0 * h + (h / 40.0) ** 3 * 4e4) / 1.2e6) for h in H]}


def _rounded_sheet():
    Ms80 = 1.0 / MU0
    H = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1e3, 1e4, 1e5]
    return {"law": "table", "H_A_m": H, "B_T": [round(MU0 * (h + Ms80 * h / (Ms80 / 79.0 + h)), 3) for h in H]}


@pytest.mark.parametrize("bh,reason", [(_threshold_onset(), "zero_initial_slope"), (_rounded_sheet(), "zero_initial_slope")],
                         ids=["threshold_onset", "rounded_to_1_mT"])
def test_an_undetermined_initial_slope_is_said(bh, reason):
    """The law's initial relative permeability, Material::mu_r of every linear consumer, is exactly 1 for these two
    tables (an onset steeper than quadratic sampled from 10 A/m; a mu_r 80 sheet rounded to 1 mT whose first rows read
    0.000 T): a warning says so (the reference's cases threshold_onset and rounded_1mT_mu_80)."""
    doc = design(bh)
    assert resolved_material(doc)["mu_r"] == 1.0
    f = _finding(findings(doc), "law.initial_slope_undetermined")
    assert f["kind"] == "warning" and f["where"] == "/materials/steel/bh", f
    d = f["details"]
    assert d["reason"] == reason and d["mu_r_initial"] == 1.0 and d["limit"] == 0.1, d
    assert "mu_r_first_row" in d and "first_row_fraction" in d, d
    assert "add rows at low field" in f["hint"], f["hint"]


def test_a_first_row_beyond_the_linear_range_is_said():
    """Six rows from 10 A/m of a mu_r 1e5 curve (Js 0.75 T): every row is past the knee (first row 0.66 of the last's
    M), so the initial slope comes from no data."""
    Ms = 0.75 / MU0
    H = [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
    f = _finding(findings(design({"law": "table", "H_A_m": H, "M_A_m": [Ms * h / (Ms / (1e5 - 1) + h) for h in H]})),
                 "law.initial_slope_undetermined")
    d = f["details"]
    assert d["reason"] == "first_row_beyond_linear_range" and d["first_row_fraction"] > 0.5, d


# ---------------------------------------------------------------------------------------------- resolution, repair
def _noisy(fall: float, rows_after=0):
    """The steel table with its last row's M below the previous row's by `fall` times the default resolution; with
    rows_after > 0, that many extra rows after it, each falling by `fall` again (a drift). The resolution depends on
    the largest B, which the falls change slightly: three passes make the falls exact multiples of the final one."""
    H = list(H_ROWS) + [1e5 + 1e4 * k for k in range(1, rows_after + 1)]
    B = B_rows(H)
    M11 = B[11] / MU0 - H[11]
    for _ in range(3):
        res = res_M_default(H, B)
        for k in range(rows_after + 1):
            B[12 + k] = MU0 * (H[12 + k] + M11 - fall * res * (k + 1))
    return H, B


def test_a_fall_within_the_resolution_is_accepted_and_fitted():
    H, B = _noisy(0.5)
    doc = design(table(H_A_m=H, B_T=B))
    assert findings(doc) == []
    bv = resolved_material(doc)["bh"]["checks"]["below_vacuum"]
    res = res_M_default(H, B)
    assert bv["result"] == "within_resolution" and bv["rows"] == [12], bv
    assert abs(bv["largest_drop_A_m"] - 0.5 * res) <= 1e-6 * res and abs(bv["resolution_A_m"] - res) <= 1e-9 * res, bv
    # the isotonic fit pools the two rows: each moves by half the fall
    assert abs(bv["largest_change_A_m"] - 0.25 * res) <= 1e-6 * res, bv


def test_a_fall_beyond_the_resolution_is_refused_with_its_rows():
    H, B = _noisy(3.0)
    e = refused(design(table(H_A_m=H, B_T=B)))
    assert e.code == "law.below_vacuum" and e.where == "/materials/steel/bh", (e.code, e.where)
    res = res_M_default(H, B)
    assert e.details["rows"] == [12] and abs(e.details["largest_drop_A_m"] - 3 * res) <= 1e-6 * res, e.details
    assert abs(e.details["resolution_A_m"] - res) <= 1e-9 * res, e.details
    r = e.details["resolution_needed"]["B_T"]
    assert abs(r - MU0 * (e.details["largest_drop_A_m"] - 1e-3 * max(H))) <= 1e-12 * r, (r, e.details)  # mu0 (D - res_H)
    assert f"{r:.3g}" in str(e) or f"{r:.4g}" in str(e) or repr(r) in str(e), str(e)


def test_the_needed_resolution_accepts_the_table_and_no_less():
    H, B = _noisy(3.0)
    r = refused(design(table(H_A_m=H, B_T=B))).details["resolution_needed"]["B_T"]
    assert resolved_material(design(table(H_A_m=H, B_T=B, resolution={"B_T": r})))["bh"]["checks"]["below_vacuum"]["result"] == "within_resolution"
    e = refused(design(table(H_A_m=H, B_T=B, resolution={"B_T": 0.99 * r})))
    assert e.code == "law.below_vacuum", (e.code, str(e))


def test_a_dense_noisy_table_is_fitted_and_said():
    """200 rows with noise within the default resolution (the reference's dense_noisy_within_resolution): accepted, but
    119 rows are replaced by the monotone fit and 68 segments become flat, so the differential permeability is not
    the data's: a warning law.below_vacuum says so. The 16-row table whose fit changes two rows gets none (above)."""
    spec = importlib.util.spec_from_file_location("bh_ref_noisy", ROOT / "tests" / "reference" / "bh_object_table_reference.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    doc = design({"law": "table", **ref.dense_noisy()})
    f = _finding(findings(doc), "law.below_vacuum")
    assert f["kind"] == "warning" and "monotone fit" in f["error"], f
    bv = resolved_material(doc)["bh"]["checks"]["below_vacuum"]
    assert bv["result"] == "within_resolution" and bv["rows_changed"] == 119 and bv["flat_segments"] == 68, bv


def test_a_slow_drift_is_caught_by_the_running_maximum():
    """Every step falls by 0.6 of the resolution; from the second step on the fall from the maximum exceeds it."""
    H, B = _noisy(0.6, rows_after=3)
    e = refused(design(table(H_A_m=H, B_T=B)))
    assert e.code == "law.below_vacuum", (e.code, str(e))
    assert e.details["rows"] == drops(H, B, res_M_default(H, B)) == [13, 14, 15], e.details


def test_a_given_resolution_accepts_the_fall():
    H, B = _noisy(3.0)
    bh = resolved_material(design(table(H_A_m=H, B_T=B, resolution={"B_T": 0.01})))["bh"]
    assert bh["checks"]["below_vacuum"]["result"] == "within_resolution", bh["checks"]


def test_repair_fits_a_fall_beyond_the_resolution_and_says_so():
    H, B = _noisy(3.0)
    doc = design(table(H_A_m=H, B_T=B, repair="monotone_fit"))
    fs = findings(doc)
    f = _finding(fs, "law.below_vacuum")
    res = res_M_default(H, B)
    assert f["kind"] == "warning" and f["where"] == "/materials/steel/bh", f
    assert f["details"]["rows"] == [12] and abs(f["details"]["largest_change_A_m"] - 1.5 * res) <= 1e-6 * res, f["details"]
    bv = resolved_material(doc)["bh"]["checks"]["below_vacuum"]
    assert bv["result"] == "repaired", bv


def test_B_equal_within_its_resolution_goes_to_the_M_check():
    """Two rows 1e3 A/m apart in saturation whose B falls by 0.9e-3 T (within the default 2.1e-3 T): not 'not
    monotone'; M falls by 0.9e-3/mu0 + 1e3 = 1716 A/m, within the resolution 1789 A/m: accepted."""
    H = H_ROWS[:12] + [5e4, 5.1e4, 1e5]
    B = B_rows(H)
    B[13] = B[12] - 0.9e-3
    res = res_M_default(H, B)
    M = [b / MU0 - h for h, b in zip(H, B)]
    assert 0.9 * res < M[12] - M[13] < res
    bh = resolved_material(design(table(H_A_m=H, B_T=B)))["bh"]
    assert bh["checks"]["below_vacuum"]["result"] == "within_resolution", bh["checks"]


# ---------------------------------------------------------------------------------------------- legacy forms
def test_legacy_forms_are_unchanged_in_resolve():
    legacy = {"kind": "iron", "bh": "table", "B": [0.5, 1.0, 1.5], "H": [100, 300, 2000]}
    for mat in (legacy, {"kind": "iron", "bh": "knee", "mu_r": 500, "B_sat": 1.5}, {"kind": "iron"}):
        doc = design("x")
        doc["materials"]["steel"] = mat
        m = resolved_material(doc)
        assert set(m) == {"kind", "mu_r", "eps_r", "tan_delta", "sigma_S_m", "rf_model"}, m
        assert m["mu_r"] == mat.get("mu_r", 1000.0)
        assert axmp.Design(doc).validate() == {"ok": True, "name": "bh_object", "parameters": {}}


def test_g0_iron_designs_resolve_without_a_bh_summary():
    for p in sorted((ROOT / "tests" / "g0" / "designs").glob("*.json")):
        doc = json.loads(p.read_text())
        if "physics" in doc or not any(isinstance(m, dict) and m.get("kind") == "iron" for m in doc.get("materials", {}).values()):
            continue
        try:
            r = json.loads(_core.resolve(json.dumps(doc)))
        except axmp.AxionMultiPhysicsError:
            continue  # the refused entries of G0
        assert all("bh" not in m for m in r["materials"].values()), p.name


# ---------------------------------------------------------------------------------------------- codes, schema
def test_the_code_rows():
    rows = {r["code"]: r for r in json.loads(_core.error_codes())}
    for code, (kinds, paths) in NEW_CODES.items():
        assert code in rows, code
        assert rows[code]["kinds"] == kinds and rows[code]["paths"] == paths and rows[code]["status"] == "raised", rows[code]
    for code in WIDENED_CODES:
        assert rows[code]["paths"] == ["model", "em"], rows[code]


SCHEMA = json.loads(_core.schema())


@pytest.mark.parametrize("bh", [table(), table(out_of_range="approach_to_saturation", Ms_A_m=MS),
                                {"law": "table", "H_A_m": H_ROWS[1:], "J_T": [MU0 * M_of(h) for h in H_ROWS[1:]],
                                 "resolution": {"J_T": 1e-3}, "repair": "monotone_fit", "curve": "normal",
                                 "interpolation": "monotone_cubic", "out_of_range": "error", "T_K": 77.0, "source": "s"},
                                "knee", "table"], ids=["B", "tail", "J_all_keys", "knee", "table"])
def test_the_schema_accepts_what_the_parser_accepts(bh):
    doc = design(bh)
    if bh == "table":
        doc["materials"]["steel"].update({"B": [0.5, 1.0, 1.5], "H": [100, 300, 2000]})
    jsonschema.validate(doc, SCHEMA)
    axmp.Design(doc).validate()


@pytest.mark.parametrize("bh,code", [(table(J_T=[0.1] * 13), "law.table_invalid"),
                                     ({"law": "table", "H_A_m": H_ROWS}, "law.table_invalid"),
                                     (table(out_of_range="clamp"), "law.unknown_option"),
                                     (table(interpolation="linear"), "law.unknown_option"),
                                     (table(extra=1), ""), ({"H_A_m": H_ROWS, "B_T": B_rows()}, ""),
                                     (table(law="no_such_law"), "law.unknown_kind"), ("spline", "")],
                         ids=["two_columns", "no_column", "clamp", "linear", "unknown_key", "no_law", "unknown_law", "unknown_string"])
def test_the_schema_refuses_what_the_parser_refuses(bh, code):
    """Both refuse; the parser with its code where the refusal is specific to the law ("" marks the parser's generic
    texts: an unknown key, a missing key, the legacy unknown model)."""
    doc = design(bh)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(doc, SCHEMA)
    e = refused(doc)
    assert (e.code or "") == code, (e.code, str(e))


# ---------------------------------------------------------------------------------------------- model documents
def _model_doc(bh, **material):
    doc = json.loads((ROOT / "cpp" / "tests" / "data" / "model" / "busbar.json").read_text())
    mat = {"kind": "iron", "bh": bh}
    mat.update(material)
    doc["materials"]["steel"] = mat
    return doc


@pytest.mark.parametrize("case", [c for c in CASES if c[0] in (
    "H_not_increasing", "J_given_as_B", "remanent_origin", "unknown_law", "clamp", "two_columns", "Ms_without_tail",
    "legacy_B_beside_object")], ids=lambda c: c[0])
def test_a_model_document_refuses_the_same_table_the_same_way(case):
    _, bh, extra, code, where, details, words = case
    em = refused(design(bh, **extra))
    assert em.code == code and em.where == where, (em.code, em.where)
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(_model_doc(bh, **extra)).validate()
    m = e.value
    assert (m.code, m.where, m.details) == (em.code, em.where, em.details), ((m.code, m.where), (em.code, em.where))
    assert str(m) == str(em), (str(m), str(em))


def test_a_model_document_lists_the_same_warnings():
    H = H_ROWS[:9]
    bh = {"law": "table", "H_A_m": H, "B_T": B_rows(H)}
    em = _finding(findings(design(bh)), "law.ends_before_saturation")
    v = axmp.Design(_model_doc(bh)).validate()
    found = [w for w in v["warnings"] if w.get("code") == "law.ends_before_saturation"]
    assert len(found) == 1, v["warnings"]
    w = found[0]
    assert (w["where"], w["details"], w["error"]) == (em["where"], em["details"], em["error"]), (w, em)


def test_explain_renders_an_object_law():
    doc = _model_doc(table())
    j = axmp.Design(doc).explain(json=True)
    bh = j["materials"]["steel"]["bh"]
    assert bh["law"] == "table" and bh["input"] == "B_T", bh
    assert bh["mu_r_initial"] == resolved_material(design(table()))["bh"]["mu_r_initial"], bh
    text = axmp.Design(doc).explain()
    assert "magnetic law table" in text, text


# ---------------------------------------------------------------------------------------------- the reference data
def test_the_reference_data_is_the_reference_modules_output():
    spec = importlib.util.spec_from_file_location("bh_ref", ROOT / "tests" / "reference" / "bh_object_table_reference.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    want = ref.document()
    got = json.loads((ROOT / "cpp" / "tests" / "data" / "bh_object_table_reference.json").read_text())

    def same(a, b, path):
        if isinstance(a, dict):
            assert isinstance(b, dict) and set(a) == set(b), path
            for k in a:
                same(a[k], b[k], f"{path}/{k}")
        elif isinstance(a, list):
            assert isinstance(b, list) and len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b)):
                same(x, y, f"{path}/{i}")
        elif isinstance(a, float) and not isinstance(a, bool):
            assert abs(a - b) <= 1e-12 * max(abs(a), abs(b), 1e-300), (path, a, b)
        else:
            assert a == b, (path, a, b)

    same(want, got, "")


# ---------------------------------------------------------------------------------------------- documentation
def test_the_documentation_names_the_object_law():
    fmt = (ROOT / "docs" / "design_format.md").read_text()
    for w in ('"H_A_m"', '"M_A_m"', '"J_T"', "approach_to_saturation", "monotone_fit", "law.below_vacuum",
              "law.not_monotone", "law.extrapolated", "law_out_of_range", "asinh"):
        assert w in fmt, w
    assert "H_A_m" in (ROOT / "llms.txt").read_text()
    changelog = (ROOT / "CHANGELOG.md").read_text()
    unreleased = changelog.split("## [", 2)[1] if "## [" in changelog else changelog
    assert "Unreleased" in unreleased and "H_A_m" in unreleased, unreleased[:400]
    codes = (ROOT / "docs" / "reference" / "error_codes.md").read_text()
    for c in NEW_CODES:
        assert c in codes, c
