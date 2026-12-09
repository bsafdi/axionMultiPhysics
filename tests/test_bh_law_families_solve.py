"""Solves with the analytic, expression, temperature and effective B-H laws (docs/design_format.md, materials): every
kind converges in a saturating pot core (2D); two definitions of one law give one solve; a cut is not an
extrapolation; an expression law used beyond its range at the converged state is reported and, with out_of_range
"error", marks the results.

The pot core and its winding are those of tests/test_bh_object_solve.py (a frame r 0.02-0.10 m, z +-0.05 m, thickness
0.01 m, 3000 ampere-turns; 2D order 2). References: the other definition of the same law (a Brauer law and the
expression of its reluctivity agree to 1e-12 in H and w, so their solves agree to the Newton tolerance; a temperature
family at a member's temperature is that member, so its solve is the member's bit for bit).
"""
from __future__ import annotations

import copy
import json

import pytest

import axionmultiphysics as axmp
from axionmultiphysics import _core

MU0 = 1.25663706212e-6
TANH = {"law": "tanh", "Js_T": 1.8, "mu_r_initial": 5000.0}
BRAUER = {"law": "brauer", "k1_m_H": 30.0, "k2_1_T2": 2.0, "k3_m_H": 120.0}
KINDS = {
    "langevin": {"law": "langevin", "Js_T": 1.6, "mu_r_initial": 5000.0},
    "brillouin": {"law": "brillouin", "Ms_A_m": 1.2e6, "a_A_m": 400.0, "J": 1.5},
    "tanh": TANH,
    "froehlich_kennelly": {"law": "froehlich_kennelly", "Js_T": 2.0, "mu_r_initial": 1e4},
    "arctan": {"law": "arctan", "Ms_A_m": 1.4e6, "a_A_m": 200.0},
    "brauer": BRAUER,
    "marrocco": {"law": "marrocco", "alpha": 6.0, "tau": 1000.0, "c": 1.0, "epsilon": 2e-4},
    "smooth_knee": {"law": "smooth_knee", "mu_r": 1000.0, "B_sat_T": 1.6},
    "knee": {"law": "knee", "mu_r": 1000.0, "B_sat_T": 1.6, "allow_c0": True},
    "expression": {"law": "expression", "of": ["B_mag"], "gives": "nu_m_H", "expr": "k1*exp(k2*B_mag^2) + k3",
                   "parameters": {"k1": 30.0, "k2": 2.0, "k3": 120.0}, "range": {"B_mag": [0, 2.2]}},
    "temperature": {"law": "temperature", "at_T_K": 150.0, "curves": [dict(TANH, T_K=77.0),
                                                                      {"law": "langevin", "T_K": 293.0, "Js_T": 1.5,
                                                                       "mu_r_initial": 3000.0}]},
    "effective": {"law": "effective", "method": "first_harmonic", "sinusoidal": "H", "of_law": TANH,
                  "range": {"B_mag": [0, 3.0]}},
}


def pot(bh, name, NI=3000.0) -> dict:
    core = {"frame": {"r": [0.02, 0.10], "z": [-0.05, 0.05], "thickness": 0.01}}
    coil = {"rect": {"r": [0.035, 0.085], "z": [-0.03, 0.03]}}
    return {"schema": "axionmultiphysics.design/1", "name": name, "materials": {"core": {"kind": "iron", "bh": bh}},
            "regions": [{"name": "pot", "shape": core, "material": "core", "mesh_size": 0.004},
                        {"name": "coil", "shape": coil, "material": "winding"}],
            "windings": [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": NI}],
            "mesh": {"order": 2, "size": 0.02}}


def solve(doc, **kw):
    return axmp.Design(copy.deepcopy(doc)).solve(**kw)


def untimed(x):
    if isinstance(x, dict):
        return {k: untimed(v) for k, v in x.items()
                if not (k in ("seconds", "timing") or k.endswith("_seconds") or k.endswith("_s"))}
    if isinstance(x, list):
        return [untimed(v) for v in x]
    return x


@pytest.mark.parametrize("kind", list(KINDS))
def test_every_kind_converges_in_a_saturating_core(kind):
    """3000 ampere-turns saturate the core (above 1.5 T in it for every law here); the Newton solve converges with no
    mark and no law finding beyond the parse-time ones (a cut law: law.continued; the knee: law.not_smooth)."""
    r = solve(pot(KINDS[kind], f"law_{kind}"))
    d = r.data
    assert d["static"]["poloidal"]["solver"]["converged"] is True, d["static"]["poloidal"]["solver"].get("reason")
    assert r.status == "converged" and "status" not in d, d.get("status")
    assert d["fields"]["by_region_T"]["pot"] > 1.0, d["fields"]["by_region_T"]
    # the law findings only: the pot's force layer is squeezed by its winding to half an element, an info finding of the
    # force post-processing (forces.layer_squeezed) that does not depend on the law
    codes = sorted(f["code"] for f in d.get("findings", []) if f["code"].startswith("law."))
    allowed = {"brauer": ["law.continued"], "marrocco": ["law.continued"], "expression": ["law.continued"],
               "knee": ["law.not_smooth"]}.get(kind, [])
    assert codes == allowed, codes
    assert not [w for w in d["warnings"] if not w.startswith(("law.", "forces."))], d["warnings"]  # no solver warning


def test_two_definitions_of_one_law_give_one_solve():
    """The Brauer law and the expression of its reluctivity: the same converged field to the Newton tolerance (the
    laws agree to 1e-12)."""
    a = solve(pot(BRAUER, "law_brauer_a"), threads=1).data
    b = solve(pot(KINDS["expression"], "law_brauer_b"), threads=1).data
    Ba, Bb = a["fields"]["by_region_T"]["pot"], b["fields"]["by_region_T"]["pot"]
    assert abs(Ba - Bb) <= 1e-8 * Ba, (Ba, Bb)


def test_a_temperature_family_at_a_member_solves_as_the_member():
    fam = dict(KINDS["temperature"], at_T_K=77.0)
    a = solve(pot(fam, "law_member"), threads=1).data
    b = solve(pot(dict(TANH, T_K=77.0), "law_member"), threads=1).data
    assert untimed(a["fields"]) == untimed(b["fields"]), "the family at a member's T_K is the member"
    assert untimed(a["static"]["poloidal"]["solver"]["history"]) == untimed(b["static"]["poloidal"]["solver"]["history"])


def test_a_cut_is_not_an_extrapolation():
    """A Brauer core driven far past its cut (1e5 ampere-turns: H of order 3e5 A/m against about 1e5 A/m at the cut):
    converged, law.continued only, no law.extrapolated (the cut is part of the law, whose range is every B)."""
    d = solve(pot(BRAUER, "law_brauer_deep", NI=1e5)).data
    cut = json.loads(_core.resolve(json.dumps(pot(BRAUER, "x"))))["materials"]["core"]["bh"]["cut"]["B_T"]
    assert d["static"]["poloidal"]["solver"]["converged"] is True
    assert d["static"]["nonlinear"]["regions"]["pot"]["B_max_T"] > cut, (d["static"]["nonlinear"]["regions"], cut)
    assert [f["code"] for f in d.get("findings", []) if f["code"].startswith("law.")] == ["law.continued"], d.get("findings")
    assert not [w for w in d["warnings"] if not w.startswith(("law.", "forces."))], d["warnings"]  # no solver warning


@pytest.mark.parametrize("oor,status", [("saturation", "converged"), ("error", "law_out_of_range")])
def test_an_expression_beyond_its_range_is_reported(oor, status):
    """An expression law H = 200 B + 50 B^3 on [0, 1.2 T] (no cut): the converged core exceeds 1.2 T, so the
    continuation is used: law.extrapolated with the final pass's counts; "error" marks the results."""
    bh = {"law": "expression", "of": ["B_mag"], "gives": "H_A_m", "expr": "200*B_mag + 50*B_mag^3",
          "range": {"B_mag": [0, 1.2]}, "out_of_range": oor}
    r = solve(pot(bh, f"law_expr_{oor}"))
    d = r.data
    assert r.status == status, (r.status, d.get("status"))
    f = [x for x in d["findings"] if x["code"] == "law.extrapolated"]
    assert len(f) == 1, d["findings"]
    det = f[0]["details"]
    reg = d["static"]["nonlinear"]["regions"]["pot"]
    assert det["B_data_max_T"] == 1.2 and det["points"] == reg["extrapolated_points"] > 0, (det, reg)
    assert det["out_of_range"] == oor, det
