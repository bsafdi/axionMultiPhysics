"""The analytic, expression, temperature and effective kinds of a material's object B-H law (docs/design_format.md,
materials): their grammar, parameter checks, cuts, codes, JSON pointers and details, the initial permeability they
define, the ``bh`` summary of ``resolve``, the JSON Schema, model documents, the example curves and the docs. No solve
here (tests/test_bh_law_families_solve.py solves; cpp/tests/test_bh_law_families.cpp checks the laws' numbers against
tests/reference/bh_law_families_reference.py).

References, independent of the implementation: the closed forms of the laws (initial permeability 1 + M'(0), the
saturation polarization mu0 Ms, Brauer's cut where k1 exp(k2 B^2)(1 + 2 k2 B^2) + k3 = 1/mu0 found here by bisection,
the cut of an H-driven expression where its differential permeability returns to mu0), the definitions of the checks.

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
NU_VAC = 1.0 / MU0
P = "/materials/steel"
KINDS = ["table", "langevin", "brillouin", "tanh", "froehlich_kennelly", "arctan", "brauer", "marrocco", "smooth_knee",
         "knee", "expression", "temperature", "effective"]
NEW_CODES = {
    "law.continued": (["warning"], ["model", "em"]),
    "law.parameter_invalid": (["error"], ["model", "em"]),
    "law.expression_invalid": (["error"], ["model", "em"]),
    "law.temperature_out_of_range": (["error"], ["model", "em"]),
    "law.not_smooth": (["error", "warning"], ["model", "em"]),
}
WIDENED_CODES = ["law.range_missing", "law.unknown_field"]

# one minimal accepted document per kind (the design's factory table), and the findings each gives at parse time
LANGEVIN = {"law": "langevin", "Ms_A_m": 1e6, "a_A_m": 100.0}
TANH = {"law": "tanh", "Js_T": 1.8, "mu_r_initial": 5000.0}
_H13 = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1e3, 1e4, 1e5]
_MS, _A = 2.0 / MU0, 2.0 / MU0 / (1e4 - 1)
FK_TABLE = {"law": "table", "H_A_m": _H13, "B_T": [MU0 * (h + _MS * h / (_A + h)) for h in _H13]}
MINIMAL = {
    "langevin": (LANGEVIN, []),
    "brillouin": ({"law": "brillouin", "Ms_A_m": 1e6, "a_A_m": 100.0, "J": 1.0}, []),
    "tanh": (TANH, []),
    "froehlich_kennelly": ({"law": "froehlich_kennelly", "Js_T": 2.0, "mu_r_initial": 1e4}, []),
    "arctan": ({"law": "arctan", "Ms_A_m": 1e6, "a_A_m": 100.0}, []),
    "brauer": ({"law": "brauer", "k1_m_H": 30.0, "k2_1_T2": 2.0, "k3_m_H": 120.0}, ["law.continued"]),
    "marrocco": ({"law": "marrocco", "alpha": 6.0, "tau": 1000.0, "c": 1.0, "epsilon": 2e-4}, ["law.continued"]),
    "smooth_knee": ({"law": "smooth_knee", "mu_r": 1000.0, "B_sat_T": 1.6}, []),
    "knee": ({"law": "knee", "mu_r": 1000.0, "B_sat_T": 1.6, "allow_c0": True}, ["law.not_smooth"]),
    "expression": ({"law": "expression", "of": ["B_mag"], "gives": "H_A_m", "expr": "800*B_mag",
                    "range": {"B_mag": [0, 2]}}, []),
    "temperature": ({"law": "temperature", "at_T_K": 50.0, "curves": [dict(LANGEVIN, T_K=4.2),
                                                                      {"law": "langevin", "T_K": 77.0, "Ms_A_m": 9e5,
                                                                       "a_A_m": 100.0}]}, []),
    "effective": ({"law": "effective", "method": "first_harmonic", "sinusoidal": "H", "of_law": TANH,
                   "range": {"B_mag": [0, 2.5]}}, []),
}


def design(bh, **material) -> dict:
    mat = {"kind": "iron", "bh": bh}
    mat.update(material)
    return {"schema": "axionmultiphysics.design/1", "name": "bh_law",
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


def the(fs, code):
    got = [f for f in fs if f["code"] == code]
    assert len(got) == 1, (code, fs)
    return got[0]


def brauer_cut(k1, k2, k3):
    """B where k1 exp(k2 B^2)(1 + 2 k2 B^2) + k3 = 1/mu0, by bisection (the derivative increases)."""
    lo, hi = 0.0, math.sqrt(math.log((NU_VAC - k3) / k1) / k2)
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if k1 * math.exp(k2 * m * m) * (1 + 2 * k2 * m * m) + k3 > NU_VAC:
            hi = m
        else:
            lo = m
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------------------------- accepted kinds
@pytest.mark.parametrize("kind", list(MINIMAL))
def test_every_kind_is_accepted_with_its_summary_and_mu_r(kind):
    """Each kind's minimal document: accepted; the findings it must give (a cut law: law.continued; the knee with
    allow_c0: law.not_smooth as a warning) and no other; resolve's bh summary names the kind with the common details;
    the material's mu_r is the law's initial relative permeability."""
    bh, want = MINIMAL[kind]
    doc = design(bh)
    v = axmp.Design(copy.deepcopy(doc)).validate()
    assert v["ok"] is True, v
    assert sorted(f["code"] for f in v.get("findings", [])) == sorted(want), v.get("findings")
    for f in v.get("findings", []):
        assert f["kind"] == "warning" and f["where"] == f"{P}/bh", f
    m = resolved_material(doc)
    s = m["bh"]
    assert s["law"] == kind and s["form"] == "object", s
    for k in ("mu_r_initial", "J_saturation_T", "J_saturation_source", "out_of_range", "curve", "T_K", "at_T_K",
              "source", "parameters", "admissibility", "cut", "energy"):
        assert k in s, (k, sorted(s))
    assert m["mu_r"] == s["mu_r_initial"], (m["mu_r"], s["mu_r_initial"])


@pytest.mark.parametrize("kind,mu_r", [("langevin", 1 + 1e6 / 300.0), ("arctan", 1 + 2e6 / (math.pi * 100.0)),
                                       ("brillouin", 1 + 1e6 * 2 / (3 * 100.0)), ("tanh", 5000.0),
                                       ("froehlich_kennelly", 1e4), ("brauer", 1 / (MU0 * 150.0)),
                                       ("marrocco", 1 / 2e-4), ("smooth_knee", 1000.0), ("knee", 1000.0),
                                       ("expression", 1 / (MU0 * 800.0))])
def test_the_initial_permeability_of_each_family(kind, mu_r):
    """1 + M'(0) of the closed form (Langevin Ms/(3a), arctan 2 Ms/(pi a), Brillouin Ms (J+1)/(3 J a), tanh and
    Froehlich-Kennelly from mu_r_initial), 1/(mu0 (k1 + k3)) for Brauer, 1/epsilon for Marrocco: to 1e-13."""
    m = resolved_material(design(MINIMAL[kind][0]))
    assert abs(m["mu_r"] / mu_r - 1) <= 1e-13, (m["mu_r"], mu_r)


def test_the_saturation_polarization_and_the_brauer_cut():
    """J_saturation_T: mu0 Ms for a family (Js_T as given), B_sat (1 - 1/mu_r) for the knees, and for Brauer the cut,
    found here by bisection, with J = B_c - mu0 H(B_c), in law.continued's details and the summary."""
    assert resolved_material(design(TANH))["bh"]["J_saturation_T"] == pytest.approx(1.8, rel=1e-15)
    sk = resolved_material(design(MINIMAL["smooth_knee"][0]))["bh"]
    assert sk["J_saturation_T"] == pytest.approx(1.6 * (1 - 1e-3), rel=1e-14) and sk["J_saturation_source"] == "closed_form"
    k1, k2, k3 = 30.0, 2.0, 120.0
    Bc = brauer_cut(k1, k2, k3)
    Hc = Bc * (k1 * math.exp(k2 * Bc * Bc) + k3)
    doc = design(MINIMAL["brauer"][0])
    s = resolved_material(doc)["bh"]
    assert s["cut"]["B_T"] == pytest.approx(Bc, rel=1e-12) and s["cut"]["H_A_m"] == pytest.approx(Hc, rel=1e-11), s["cut"]
    assert s["J_saturation_T"] == pytest.approx(Bc - MU0 * Hc, rel=1e-12) and s["J_saturation_source"] == "cut", s
    f = the(findings(doc), "law.continued")
    assert f["details"]["cut_B_T"] == pytest.approx(Bc, rel=1e-12), f
    assert f["details"]["J_cut_T"] == pytest.approx(Bc - MU0 * Hc, rel=1e-12), f
    assert "1/mu0" in f["error"] and "steel" in f["error"], f["error"]


def test_the_alternative_parameters_give_the_same_law():
    """Js_T and Ms_A_m = Js_T/mu0; mu_r_initial and a_A_m = Ms/(3 (mu_r_initial - 1)) (Langevin): the same mu_r and
    summary numbers (to 1e-14 where a is computed), and the summary lists the keys given."""
    a = resolved_material(design({"law": "langevin", "Js_T": 1.6, "a_A_m": 120.0}))
    b = resolved_material(design({"law": "langevin", "Ms_A_m": 1.6 / MU0, "a_A_m": 120.0}))
    assert a["mu_r"] == b["mu_r"] and a["bh"]["J_saturation_T"] == b["bh"]["J_saturation_T"]
    assert sorted(a["bh"]["parameters"]["given"]) == ["Js_T", "a_A_m"], a["bh"]["parameters"]
    c = resolved_material(design({"law": "langevin", "Js_T": 1.6, "mu_r_initial": 5000.0}))
    assert c["bh"]["parameters"]["a_A_m"] == pytest.approx(1.6 / MU0 / (3 * 4999.0), rel=1e-14)
    assert c["mu_r"] == pytest.approx(5000.0, rel=1e-14)


# ---------------------------------------------------------------------------------------------- refusals
def _cases():
    L = LANGEVIN
    E = MINIMAL["expression"][0]
    T = MINIMAL["temperature"][0]
    F = MINIMAL["effective"][0]
    B = MINIMAL["brauer"][0]
    M = MINIMAL["marrocco"][0]
    pi = "law.parameter_invalid"
    return [
        # (id, bh, code, where, details subset, words of the message)
        ("Ms_negative", dict(L, Ms_A_m=-1.0), pi, f"{P}/bh/Ms_A_m", {"parameter": "Ms_A_m", "value": -1.0, "valid": "> 0"}, []),
        ("a_zero", dict(L, a_A_m=0.0), pi, f"{P}/bh/a_A_m", {"parameter": "a_A_m", "valid": "> 0"}, []),
        ("mu_r_initial_1", {"law": "tanh", "Js_T": 1.8, "mu_r_initial": 1.0}, pi, f"{P}/bh/mu_r_initial",
         {"parameter": "mu_r_initial", "valid": "> 1"}, []),
        ("J_zero", {"law": "brillouin", "Ms_A_m": 1e6, "a_A_m": 100.0, "J": 0.0}, pi, f"{P}/bh/J", {"parameter": "J"}, []),
        ("Ms_and_Js", dict(L, Js_T=1.2), pi, f"{P}/bh", {"exactly_one_of": ["Ms_A_m", "Js_T"]}, []),
        ("neither_a", {"law": "langevin", "Ms_A_m": 1e6}, pi, f"{P}/bh", {"exactly_one_of": ["a_A_m", "mu_r_initial"]}, []),
        ("brauer_k2", dict(B, k2_1_T2=0.0), pi, f"{P}/bh/k2_1_T2", {"parameter": "k2_1_T2", "valid": "> 0"}, []),
        ("brauer_k3", dict(B, k3_m_H=-1.0), pi, f"{P}/bh/k3_m_H", {"parameter": "k3_m_H", "valid": ">= 0"}, []),
        ("brauer_below_vacuum", dict(B, k1_m_H=8e5), "law.below_vacuum", f"{P}/bh",
         {"initial_dHdB": 8e5 + 120.0}, ["vacuum"]),
        ("marrocco_eps", dict(M, epsilon=1.0), pi, f"{P}/bh/epsilon", {"parameter": "epsilon", "valid": "(0, 1)"}, []),
        ("marrocco_c_below_1", dict(M, c=0.9), pi, f"{P}/bh/c", {"parameter": "c"}, []),
        ("marrocco_no_cut", dict(M, c=1.0, alpha=0.5), pi, f"{P}/bh/c", {"parameter": "c"}, ["alpha"]),
        ("smooth_knee_width", {"law": "smooth_knee", "mu_r": 1000.0, "B_sat_T": 1.6, "knee_width_T": 1.6}, pi,
         f"{P}/bh/knee_width_T", {"parameter": "knee_width_T"}, []),
        ("knee_without_allow_c0", {"law": "knee", "mu_r": 1000.0, "B_sat_T": 1.6}, "law.not_smooth", f"{P}/bh",
         {"law": "knee", "jump_at_B_T": 1.6}, ["smooth_knee", "allow_c0"]),
        ("knee_allow_c0_false", {"law": "knee", "mu_r": 1000.0, "B_sat_T": 1.6, "allow_c0": False}, "law.not_smooth",
         f"{P}/bh/allow_c0", {"law": "knee"}, []),
        # expressions
        ("unknown_field", dict(E, of=["X_mag"]), "law.unknown_field", f"{P}/bh/of/0",
         {"field": "X_mag", "valid": ["T", "p", "B_mag", "H_mag", "c_<species>"]}, []),
        ("field_T", dict(E, of=["T"], range={"T": [0, 2]}), "law.not_applicable", f"{P}/bh/of", {}, ["B_mag", "H_mag"]),
        ("two_fields", dict(E, of=["B_mag", "H_mag"]), "law.not_applicable", f"{P}/bh/of", {}, []),
        ("gives_B_of_B", dict(E, gives="B_T"), "law.unknown_option", f"{P}/bh/gives",
         {"option": "gives", "value": "B_T", "valid": ["H_A_m", "nu_m_H"]}, []),
        ("no_range", {k: v for k, v in E.items() if k != "range"}, "law.range_missing", f"{P}/bh/range",
         {"field": "B_mag"}, []),
        ("range_not_from_0", dict(E, range={"B_mag": [0.1, 2]}), pi, f"{P}/bh/range/B_mag", {}, []),
        ("too_long", dict(E, expr="800*B_mag" + "+0*B_mag" * 600), "law.expression_invalid", f"{P}/bh/expr",
         {"limit": 4096}, []),
        ("not_through_origin", dict(E, expr="800*B_mag + 5"), "law.expression_invalid", f"{P}/bh/expr",
         {"value_at_0": 5.0}, ["origin"]),
        ("not_finite", dict(E, expr="800*B_mag/(B_mag - 1)"), "law.expression_invalid", f"{P}/bh/expr", {}, []),
        ("decreasing", dict(E, expr="800*B_mag - 600*B_mag^2"), "law.not_monotone", f"{P}/bh/expr", {"of": "B_mag"}, []),
        ("below_vacuum_at_0", dict(E, expr="1e6*B_mag"), "law.below_vacuum", f"{P}/bh", {}, ["vacuum"]),
        ("approach_on_expression", dict(E, out_of_range="approach_to_saturation"), "law.unknown_option",
         f"{P}/bh/out_of_range", {}, ["table"]),
        ("clamp_on_expression", dict(E, out_of_range="clamp"), "law.unknown_option", f"{P}/bh/out_of_range", {},
         ["tangent"]),
        # temperature
        ("outside_temperatures", dict(T, at_T_K=300.0), "law.temperature_out_of_range", f"{P}/bh/at_T_K",
         {"at_T_K": 300.0, "T_K_min": 4.2, "T_K_max": 77.0, "members_T_K": [4.2, 77.0]}, ["extrapolated"]),
        ("below_temperatures", dict(T, at_T_K=1.0), "law.temperature_out_of_range", f"{P}/bh/at_T_K", {"T_K_min": 4.2}, []),
        ("members_unsorted", dict(T, curves=list(reversed(T["curves"]))), pi, f"{P}/bh/curves/1/T_K", {}, []),
        ("nested_temperature", dict(T, curves=[dict(T, T_K=4.2)]), "law.not_applicable", f"{P}/bh/curves/0/law", {}, []),
        ("member_at_T_K", dict(T, curves=[dict(LANGEVIN, T_K=4.2, at_T_K=4.2), T["curves"][1]]), "law.not_applicable",
         f"{P}/bh/curves/0/at_T_K", {}, []),
        ("member_bad_parameter", dict(T, curves=[dict(LANGEVIN, T_K=4.2, a_A_m=-1.0), T["curves"][1]]), pi,
         f"{P}/bh/curves/0/a_A_m", {"parameter": "a_A_m"}, []),
        ("temperature_interpolation", dict(T, interpolation="cubic_in_T"), "law.unknown_option",
         f"{P}/bh/interpolation", {}, []),
        ("at_T_K_without_T_K", dict(LANGEVIN, at_T_K=77.0), "law.not_applicable", f"{P}/bh/at_T_K", {}, ["T_K"]),
        ("at_T_K_not_T_K", dict(LANGEVIN, T_K=4.2, at_T_K=77.0), "law.temperature_out_of_range", f"{P}/bh/at_T_K", {}, []),
        # effective
        ("effective_method", dict(F, method="mean"), "law.unknown_option", f"{P}/bh/method", {}, []),
        ("effective_sinusoidal", dict(F, sinusoidal="J"), "law.unknown_option", f"{P}/bh/sinusoidal", {}, []),
        ("effective_of_effective", dict(F, of_law=F), "law.not_applicable", f"{P}/bh/of_law/law", {}, []),
        ("effective_without_range", {k: v for k, v in F.items() if k != "range"}, "law.range_missing",
         f"{P}/bh/range", {"field": "B_mag"}, []),
        ("effective_base_refused", dict(F, of_law=dict(TANH, Js_T=-1.0)), pi, f"{P}/bh/of_law/Js_T", {}, []),
        # an effective curve may not extend beyond its base law's data (sinusoidal B: b <= the table's B_N = 2.12 T;
        # sinusoidal H, first harmonic: b <= B_eff at the table's last H, about 2.6 T)
        ("effective_beyond_base_data_B", {"law": "effective", "method": "average_energy", "sinusoidal": "B",
                                          "of_law": FK_TABLE, "range": {"B_mag": [0, 3.0]}}, pi,
         f"{P}/bh/range/B_mag", {"parameter": "range", "value": 3.0}, []),
        ("effective_beyond_base_data_H", {"law": "effective", "method": "first_harmonic", "sinusoidal": "H",
                                          "of_law": FK_TABLE, "range": {"B_mag": [0, 3.0]}}, pi,
         f"{P}/bh/range/B_mag", {"parameter": "range", "value": 3.0}, []),
        # the energy table's Gauss nodes are checked too: NaN on (1.00031, 1.00033) T, between the sample points
        # 0.9999 and 1.00045 T, holds the node 1.0003195 T of that interval
        ("nan_at_a_gauss_node", dict(E, expr="800*B_mag + 0*sqrt((B_mag - 1.00031)*(B_mag - 1.00033))",
                                     range={"B_mag": [0, 2.2]}), "law.expression_invalid", f"{P}/bh/expr",
         {"value": "nan"}, []),
        # unknown kind: every kind listed
        ("unknown_law", {"law": "no_such_law"}, "law.unknown_kind", f"{P}/bh/law", {"law": "no_such_law", "valid": KINDS + ["plugin"]},
         []),
    ]


CASES = _cases()


@pytest.mark.parametrize("sinus,limit", [("B", MU0 * (1e5 + _MS * 1e5 / (_A + 1e5))), ("H", None)])
def test_an_effective_range_beyond_the_base_data_states_the_limit(sinus, limit):
    """The refusal's details give the largest admissible range end: the table's B_N (sinusoidal B) or the effective B
    at the table's last H (sinusoidal H, below 3 T); for sinusoidal B a range just inside that end is accepted."""
    bh = {"law": "effective", "method": "average_energy" if sinus == "B" else "first_harmonic", "sinusoidal": sinus,
          "of_law": FK_TABLE, "range": {"B_mag": [0, 3.0]}}
    e = refused(design(bh))
    valid = e.details["valid"]
    assert valid.startswith("at most ") and valid.endswith(" T (the effective curve of the base law's data)"), valid
    b_max = float(valid.split()[2])
    if limit is not None:
        assert b_max == pytest.approx(limit, rel=1e-6), (b_max, limit)  # the text's number: six digits at least
    assert 2.0 < b_max < 3.0, b_max
    if sinus == "B":
        accepted = dict(bh, range={"B_mag": [0, b_max * (1 - 1e-6)]})
        assert axmp.Design(design(accepted)).validate()["ok"] is True


def test_the_gauss_node_check_names_the_node():
    e = refused(design(dict(MINIMAL["expression"][0], expr="800*B_mag + 0*sqrt((B_mag - 1.00031)*(B_mag - 1.00033))",
                            range={"B_mag": [0, 2.2]})))
    assert e.code == "law.expression_invalid" and 1.00031 < e.details["at"] < 1.00033, (e.code, e.details)


def test_an_effective_law_is_not_suspected_for_its_effective_polarization():
    """An average-energy curve tends to (8/pi) Js = 4.58 T for Js 1.8 T: its J_saturation_T exceeds the 4 T plausibility
    limit by definition, so law.units_suspect is not raised for effective laws (its base is checked)."""
    bh = {"law": "effective", "method": "average_energy", "sinusoidal": "H", "of_law": TANH, "range": {"B_mag": [0, 4.0]}}
    s = resolved_material(design(bh))["bh"]
    assert s["J_saturation_T"] > 4.0, s["J_saturation_T"]
    assert not [f for f in findings(design(bh)) if f["code"] == "law.units_suspect"]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_a_bad_law_is_refused_with_its_code_pointer_and_details(case):
    _, bh, code, where, details, words = case
    e = refused(design(bh))
    assert e.code == code, (e.code, str(e))
    assert e.where == where, (e.where, str(e))
    for k, v in details.items():
        assert k in (e.details or {}), (k, e.details)
        got = e.details[k]
        if isinstance(v, float):
            assert got == pytest.approx(v, rel=1e-15), (k, got, v)
        else:
            assert got == v, (k, got, v)
    text = (str(e) + " " + (getattr(e, "hint", "") or "")).lower()
    for w in words:
        assert w.lower() in text, (w, text)


def test_the_expression_sandbox_refuses_everything_but_the_grammar():
    """Unknown identifiers and functions, attribute access and code: refused at /bh/expr (the expression grammar), the
    message naming what is unknown; a parameter named like the field is refused (expr.parameter_shadows_variable)."""
    E = MINIMAL["expression"][0]
    for expr, word in [("800*B_mag*T", "T"), ("system(B_mag)", "system"), ("__import__('os')", ""),
                       ("B_mag.real*800", ""), ("open(B_mag)", "open"), ("800*B_mag; 1", "")]:
        e = refused(design(dict(E, expr=expr)))
        assert e.where == f"{P}/bh/expr", (expr, e.where, str(e))
        assert word in str(e), (expr, str(e))
    e = refused(design(dict(E, parameters={"B_mag": 1.0})))
    assert e.code == "expr.parameter_shadows_variable", (e.code, str(e))


def test_local_parameters_win_over_design_parameters():
    E = dict(MINIMAL["expression"][0], expr="k*B_mag")
    doc = design(dict(E, parameters={"k": 800.0}))
    doc["parameters"] = {"k": 400.0}
    assert resolved_material(doc)["mu_r"] == pytest.approx(1 / (MU0 * 800.0), rel=1e-14)
    doc = design(E)
    doc["parameters"] = {"k": 400.0}
    assert resolved_material(doc)["mu_r"] == pytest.approx(1 / (MU0 * 400.0), rel=1e-14)


def test_an_h_driven_expression_is_cut_where_its_permeability_returns_to_mu0():
    """M = Ms sin(H/h0): dM/dH = 0 at H = pi h0/2, where the law is cut (constant M beyond); law.continued with the cut
    in H (cut_at) and B; the declared range end is the law's B at H = x_e."""
    Ms, h0 = 1e6, 1000.0
    bh = {"law": "expression", "of": ["H_mag"], "gives": "M_A_m", "expr": "Ms*sin(H_mag/h0)",
          "parameters": {"Ms": Ms, "h0": h0}, "range": {"H_mag": [0, 3000.0]}}
    doc = design(bh)
    f = the(findings(doc), "law.continued")
    Hc = math.pi * h0 / 2
    assert f["details"]["of"] == "H_mag" and f["details"]["cut_at"] == pytest.approx(Hc, rel=1e-12), f["details"]
    assert f["details"]["cut_B_T"] == pytest.approx(MU0 * (Hc + Ms), rel=1e-12), f["details"]
    s = resolved_material(doc)["bh"]
    assert s["admissibility"]["result"] == "sampled" and s["admissibility"]["cut_B_T"] == pytest.approx(MU0 * (Hc + Ms), rel=1e-12)
    assert s["J_saturation_T"] == pytest.approx(MU0 * Ms, rel=1e-12) and s["J_saturation_source"] == "cut", s


def test_an_expression_without_a_cut_is_continued_beyond_its_range():
    """No cut: the saturation continuation from the range end, over a tenth of it (B_blend_end_T = 1.1 x_e), J reported;
    out_of_range defaults to saturation; "error" is accepted."""
    bh = {"law": "expression", "of": ["B_mag"], "gives": "H_A_m", "expr": "a1*B_mag + a3*B_mag^3",
          "parameters": {"a1": 200.0, "a3": 50.0}, "range": {"B_mag": [0, 1.8]}}
    s = resolved_material(design(bh))["bh"]
    assert s["out_of_range"] == "saturation" and s["continuation"]["kind"] == "saturation", s
    assert s["continuation"]["B_blend_end_T"] == pytest.approx(1.98, rel=1e-15), s["continuation"]
    He, ge = 200 * 1.8 + 50 * 1.8 ** 3, 200 + 150 * 1.8 ** 2
    J = 1.98 - MU0 * (He + (ge + NU_VAC) * 0.18 / 2)
    assert s["J_saturation_T"] == pytest.approx(J, rel=1e-12) and s["cut"] is None, s
    assert resolved_material(design(dict(bh, out_of_range="error")))["bh"]["out_of_range"] == "error"


def test_the_knee_with_allow_c0_is_a_warning():
    doc = design(MINIMAL["knee"][0])
    f = the(findings(doc), "law.not_smooth")
    assert f["kind"] == "warning" and f["details"]["jump_at_B_T"] == 1.6, f
    e = refused(design({"law": "tanh", "Js_T": 1.8, "mu_r_initial": 5000.0, "allow_c0": True}))
    assert e.code in (None, ""), (e.code, str(e))  # allow_c0 is not a key of tanh: the parser's unknown-key text
    assert "allow_c0" in str(e)


# ---------------------------------------------------------------------------------------------- temperature
def test_a_temperature_family_reports_its_rule():
    T = MINIMAL["temperature"][0]
    s = resolved_material(design(T))["bh"]
    th = (50.0 - 4.2) / (77.0 - 4.2)
    assert s["interpolation"] == "linear_in_T" and s["bracket_T_K"] == [4.2, 77.0], s
    assert s["theta"] == pytest.approx(th, rel=1e-15) and s["members_T_K"] == [4.2, 77.0], s
    # mu_r: the theta-mix of the members' (M linear in T at fixed H)
    m1 = resolved_material(design(T["curves"][0]))["mu_r"]
    m2 = resolved_material(design(T["curves"][1]))["mu_r"]
    assert resolved_material(design(T))["mu_r"] == pytest.approx((1 - th) * m1 + th * m2, rel=1e-13)
    assert s["J_saturation_T"] == pytest.approx(MU0 * ((1 - th) * 1e6 + th * 9e5), rel=1e-13)


def test_a_temperature_family_at_a_member_is_that_member():
    T = MINIMAL["temperature"][0]
    a = resolved_material(design(dict(T, at_T_K=77.0)))
    b = resolved_material(design(T["curves"][1]))
    assert a["mu_r"] == b["mu_r"], (a["mu_r"], b["mu_r"])
    assert a["bh"]["interpolation"] == "member" and a["bh"]["member"] == 1, a["bh"]


def test_at_T_K_equal_to_T_K_changes_nothing():
    a = resolved_material(design(dict(LANGEVIN, T_K=77.0)))
    b = resolved_material(design(dict(LANGEVIN, T_K=77.0, at_T_K=77.0)))
    assert a["mu_r"] == b["mu_r"] and b["bh"]["at_T_K"] == 77.0
    assert {k: v for k, v in a["bh"].items() if k != "at_T_K"} == {k: v for k, v in b["bh"].items() if k != "at_T_K"}


def test_member_findings_carry_their_pointers():
    """A Brauer member is cut: law.continued at the member's pointer."""
    T = {"law": "temperature", "at_T_K": 50.0, "curves": [dict(MINIMAL["brauer"][0], T_K=4.2),
                                                          dict(MINIMAL["brauer"][0], T_K=77.0, k1_m_H=40.0)]}
    fs = findings(design(T))
    assert sorted(f["where"] for f in fs if f["code"] == "law.continued") == [f"{P}/bh/curves/0", f"{P}/bh/curves/1"], fs


# ---------------------------------------------------------------------------------------------- effective
@pytest.mark.parametrize("method", ["simple_energy", "average_energy", "first_harmonic"])
@pytest.mark.parametrize("sinus", ["H", "B"])
def test_an_effective_law_is_accepted_and_reported(method, sinus):
    bh = {"law": "effective", "method": method, "sinusoidal": sinus, "of_law": TANH, "range": {"B_mag": [0, 2.5]}}
    m = resolved_material(design(bh))
    s = m["bh"]
    assert s["method"] == method and s["sinusoidal"] == sinus and s["range_B_T"] == 2.5, s
    assert s["of_law"]["mu_r_initial"] == m["mu_r"] == resolved_material(design(TANH))["mu_r"], s
    assert s["resampling"]["bound"] == 1e-8 and s["resampling"]["max_deviation"] <= 1e-8, s["resampling"]
    assert s["continuation"]["B_blend_end_T"] == pytest.approx(2.75, rel=1e-15), s["continuation"]
    assert s["quadrature"] == {"rule": "gauss_kronrod_7_15", "relative_tolerance": 1e-13, "error_estimate": "quadpack_qk15"}, s["quadrature"]
    assert s["references"] and s["note"], s
    if sinus == "H":
        assert s["H_end_A_m"] > 0, s


def test_an_effective_law_of_a_table_takes_the_tables_range():
    H = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1e3, 1e4, 1e5]
    Ms, a = 2.0 / MU0, 2.0 / MU0 / (1e4 - 1)
    tab = {"law": "table", "H_A_m": H, "B_T": [MU0 * (h + Ms * h / (a + h)) for h in H]}
    s = resolved_material(design({"law": "effective", "method": "simple_energy", "sinusoidal": "B", "of_law": tab}))["bh"]
    assert s["range_B_T"] == pytest.approx(MU0 * (1e5 + Ms * 1e5 / (a + 1e5)), rel=1e-14), s


# ---------------------------------------------------------------------------------------------- shared checks
def test_mu_r_beside_a_family_is_checked():
    e = refused(design(TANH, mu_r=3000.0))
    assert e.code == "law.initial_slope_mismatch" and e.where == f"{P}/mu_r", (e.code, e.where)
    assert resolved_material(design(TANH, mu_r=5100.0))["mu_r"] == pytest.approx(5000.0, rel=1e-13)


def test_an_implausible_family_is_suspected():
    f = the(findings(design({"law": "tanh", "Js_T": 4.5, "mu_r_initial": 5000.0})), "law.units_suspect")
    assert "J_saturation_T" in f["details"]["exceeded"], f


def test_a_family_on_a_linear_material_is_not_applicable():
    doc = design(TANH)
    doc["materials"]["steel"]["kind"] = "linear"
    doc["materials"]["steel"]["mu_r"] = 10.0
    e = refused(doc)
    assert e.code == "law.not_applicable" and e.where == f"{P}/bh", (e.code, e.where)


def test_the_code_rows():
    rows = {r["code"]: r for r in json.loads(_core.error_codes())}
    for code, (kinds, paths) in NEW_CODES.items():
        assert code in rows, code
        assert rows[code]["kinds"] == kinds and rows[code]["paths"] == paths and rows[code]["status"] == "raised", rows[code]
    for code in WIDENED_CODES:
        assert rows[code]["paths"] == ["model", "em"], rows[code]


# ---------------------------------------------------------------------------------------------- schema
SCHEMA = json.loads(_core.schema())


@pytest.mark.parametrize("kind", list(MINIMAL))
def test_the_schema_accepts_every_kind(kind):
    doc = design(MINIMAL[kind][0])
    jsonschema.validate(doc, SCHEMA)
    axmp.Design(doc).validate()


@pytest.mark.parametrize("kind", [k for k in MINIMAL if k not in ("temperature", "effective")])
def test_the_schema_refuses_an_unknown_key_of_every_kind(kind):
    doc = design(dict(MINIMAL[kind][0], extra_key=1))
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(doc, SCHEMA)
    assert "extra_key" in str(refused(doc))


@pytest.mark.parametrize("bh", [dict(LANGEVIN, Js_T=1.2), {"law": "langevin", "Ms_A_m": 1e6},
                                dict(MINIMAL["temperature"][0], curves=[LANGEVIN]),
                                dict(MINIMAL["effective"][0], of_law=MINIMAL["effective"][0])],
                         ids=["both_Ms_and_Js", "no_a", "member_without_T_K", "effective_of_effective"])
def test_the_schema_refuses_what_the_parser_refuses(bh):
    doc = design(bh)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(doc, SCHEMA)
    refused(doc)


# ---------------------------------------------------------------------------------------------- model documents
def _model_doc(bh, **material):
    doc = json.loads((ROOT / "cpp" / "tests" / "data" / "model" / "busbar.json").read_text())
    mat = {"kind": "iron", "bh": bh}
    mat.update(material)
    doc["materials"]["steel"] = mat
    return doc


@pytest.mark.parametrize("case", [c for c in CASES if c[0] in (
    "Ms_negative", "brauer_below_vacuum", "knee_without_allow_c0", "unknown_field", "not_through_origin",
    "outside_temperatures", "effective_of_effective", "unknown_law")], ids=lambda c: c[0])
def test_a_model_document_refuses_the_same_law_the_same_way(case):
    _, bh, code, where, _, _ = case
    em = refused(design(bh))
    assert em.code == code and em.where == where, (em.code, em.where, str(em))
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(_model_doc(bh)).validate()
    m = e.value
    assert (m.code, m.where, m.details) == (em.code, em.where, em.details), ((m.code, m.where), (em.code, em.where))
    assert str(m) == str(em)


def test_a_model_document_lists_the_same_warnings_and_explains():
    bh = MINIMAL["brauer"][0]
    em = the(findings(design(bh)), "law.continued")
    v = axmp.Design(_model_doc(bh)).validate()
    found = [w for w in v["warnings"] if w.get("code") == "law.continued"]
    assert len(found) == 1 and found[0]["details"] == em["details"], v["warnings"]
    j = axmp.Design(_model_doc(TANH)).explain(json=True)
    assert j["materials"]["steel"]["bh"]["law"] == "tanh", j["materials"]["steel"]
    assert "magnetic law tanh" in axmp.Design(_model_doc(TANH)).explain()


# ---------------------------------------------------------------------------------------------- examples, docs, data
def test_every_example_curve_parses_and_states_its_source():
    files = sorted((ROOT / "examples" / "materials").glob("*.json"))
    kinds = set()
    assert len(files) >= 7, files
    readme = (ROOT / "examples" / "materials" / "README.md").read_text()
    for p in files:
        bh = json.loads(p.read_text())
        assert isinstance(bh, dict) and bh.get("source"), p
        kinds.add(bh["law"])
        assert p.name in readme, p.name
        v = axmp.Design(design(bh)).validate()
        assert v["ok"] is True, (p, v)
    assert {"froehlich_kennelly", "langevin", "brauer", "smooth_knee", "expression", "temperature",
            "effective"} <= kinds, kinds


def test_the_documentation_names_the_laws():
    fmt = (ROOT / "docs" / "design_format.md").read_text()
    for w in KINDS + ['"at_T_K"', '"of_law"', '"sinusoidal"', "first_harmonic", "law.continued", "law.not_smooth",
                      "law.temperature_out_of_range", "H_mag", "nu_m_H"]:
        assert w in fmt, w
    assert "material_report" in (ROOT / "llms.txt").read_text()
    changelog = (ROOT / "CHANGELOG.md").read_text()
    unreleased = changelog.split("## [", 2)[1] if "## [" in changelog else changelog
    assert "Unreleased" in unreleased and "langevin" in unreleased.lower(), unreleased[:400]
    codes = (ROOT / "docs" / "reference" / "error_codes.md").read_text()
    for c in NEW_CODES:
        assert c in codes, c
    assert "BHCurve" in (ROOT / "docs" / "comsol_export.md").read_text()


def test_the_reference_data_is_the_reference_modules_output():
    pytest.importorskip("mpmath")
    spec = importlib.util.spec_from_file_location("bh_fam_ref", ROOT / "tests" / "reference" / "bh_law_families_reference.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    want = json.loads(json.dumps(ref.reference()))
    got = json.loads((ROOT / "cpp" / "tests" / "data" / "bh_law_families_reference.json").read_text())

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
