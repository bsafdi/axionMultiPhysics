"""The `small_signal` key of an object B-H law (docs/design_format.md, object `bh`): grammar, resolution, schema,
codes. No solve (seconds).

    "bh": {"law": "table", ..., "small_signal": {"model": "differential" | "secant" | "reversible", ...}}

`differential` (the default for an object law): the tangent dH/dB at the static field in the quasi-static pickup
problems. `secant`: nu(|B|) I. `reversible`: given complex relative permeabilities along and across the bias as
functions of frequency and bias (`mu_r_parallel`, `mu_r_transverse`: {"f_Hz", "B_T", "re", "im"}), checked for
passivity at parse time (the engines' time convention is e^{-i omega t}, so a passive material has im >= 0). Legacy
string laws have no such key; the material-level `only` list is not widened.
"""
from __future__ import annotations

import copy
import json

import jsonschema
import pytest

import axionmultiphysics as axmp
from axionmultiphysics import _core

import _small_signal_cases as C

P = "/materials/fe/bh/small_signal"


def design(material: dict) -> dict:
    """The ring-core design (a pickup through an object-law region)."""
    return C.ring_core(material, C.ring_core_NI(300.0))


def refused(doc) -> axmp.AxionMultiPhysicsError:
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(copy.deepcopy(doc)).validate()
    return e.value


def resolved_bh(doc) -> dict:
    return json.loads(_core.resolve(json.dumps(doc)))["materials"]["fe"]["bh"]


def reversible(par_im=0.0, tr_im=0.0, zero=(1000.0, 1000.0), **extra) -> dict:
    """Tables that agree at zero bias (`zero`: the values along and across at B = 0) and differ from 1 mT on."""
    tab = lambda z, re, im: {"f_Hz": [1e3, 1e6], "B_T": [0.0, 1e-3, 2.5],  # noqa: E731
                             "re": [[z, re, re], [z, re, re]], "im": [[0.0, im, im], [0.0, im, im]]}
    ss = {"model": "reversible", "mu_r_parallel": tab(zero[0], 800.0, par_im),
          "mu_r_transverse": tab(zero[1], 2500.0, tr_im)}
    ss.update(extra)
    return ss


@pytest.mark.parametrize("model", [None, "differential", "secant"])
def test_models_are_accepted_and_resolved(model):
    doc = design(C.object_law(model))
    axmp.Design(copy.deepcopy(doc)).validate()
    ss = resolved_bh(doc)["small_signal"]
    assert ss["model"] == (model or "differential"), ss
    assert ss["source"] == ("default" if model is None else "given"), ss


@pytest.mark.parametrize("model", ["tangent", "incremental", "Secant", ""])
def test_an_unknown_model_is_refused_with_the_valid_ones(model):
    e = refused(design(C.object_law(model)))
    assert e.code == "law.unknown_option" and e.where == P + "/model", (e.code, e.where, str(e))
    for valid in ("differential", "secant"):
        assert valid in str(e) + (e.hint or ""), str(e)


def test_an_unknown_key_is_refused():
    e = refused(design(C.object_law("secant", frequency_Hz=1e6)))
    assert "frequency_Hz" in str(e), str(e)


def test_a_legacy_material_has_no_small_signal_key():
    """Everything new is inside the bh object: a material-level small_signal is the existing unknown-key error."""
    mat = copy.deepcopy(C.KNEE)
    mat["small_signal"] = {"model": "differential"}
    e = refused(design(mat))
    assert "small_signal" in str(e) and not (e.code or "").startswith("law."), (e.code, str(e))


def test_legacy_materials_resolve_without_a_small_signal_entry():
    for mat in (C.KNEE, C.LEGACY_TABLE):
        r = json.loads(_core.resolve(json.dumps(design(mat))))["materials"]["fe"]
        assert "small_signal" not in json.dumps(r), r


def test_reversible_data_are_accepted_and_resolved():
    doc = design(C.object_law(**reversible()))
    axmp.Design(copy.deepcopy(doc)).validate()
    ss = resolved_bh(doc)["small_signal"]
    assert ss["model"] == "reversible" and ss["source"] == "given", ss


@pytest.mark.parametrize("which", ["mu_r_parallel", "mu_r_transverse"])
def test_active_reversible_data_are_refused(which):
    """Passivity: im < 0 (a gain, in e^{-i omega t}) is refused with the rows."""
    kw = {"par_im": -1.0} if which == "mu_r_parallel" else {"tr_im": -1.0}
    e = refused(design(C.object_law(**reversible(**kw))))
    assert e.code == "law.table_invalid" and e.where == f"{P}/{which}/im", (e.code, e.where, str(e))


@pytest.mark.parametrize("drop", ["mu_r_parallel", "mu_r_transverse"])
def test_reversible_needs_both_tables(drop):
    ss = reversible()
    del ss[drop]
    e = refused(design(C.object_law(**ss)))
    assert drop in str(e), str(e)


@pytest.mark.parametrize("zero,refuse", [((1000.0, 1000.0 * (1 + 1e-7)), False), ((1000.0, 1000.0 * (1 + 1e-5)), True),
                                         ((800.0, 2500.0), True)], ids=["agree", "differ_1e-5", "differ"])
def test_reversible_tables_agree_at_zero_bias(zero, refuse):
    """At B = 0 an isotropic material has no direction: the tables along and across agree there (relative 1e-6), so
    the small-signal tensor is continuous in the bias; otherwise law.table_invalid with the frequency and both values."""
    doc = design(C.object_law(**reversible(zero=zero)))
    if not refuse:
        axmp.Design(copy.deepcopy(doc)).validate()
        return
    e = refused(doc)
    assert e.code == "law.table_invalid" and e.where == P + "/mu_r_transverse/re", (e.code, e.where, str(e))
    det = e.details if isinstance(e.details, dict) else json.loads(e.details or "{}")
    assert det["mu_r_parallel"] == zero[0] and det["mu_r_transverse"] == zero[1], det


def _table(**change) -> dict:
    t = {"f_Hz": [1e3, 1e6], "B_T": [0.0, 1.0], "re": [[1000.0, 800.0], [1000.0, 800.0]], "im": [[0.0, 0.0]] * 2}
    t.update(change)
    return t


@pytest.mark.parametrize("change,pointer", [
    ({"f_Hz": [1e6, 1e3]}, "/f_Hz/1"), ({"f_Hz": [0.0, 1e3]}, "/f_Hz/0"), ({"f_Hz": []}, "/f_Hz"),
    ({"B_T": [-0.1, 1.0]}, "/B_T/0"), ({"B_T": [1.0, 1.0]}, "/B_T/1"),
    ({"re": [[1000.0, 800.0]]}, "/re"), ({"re": [[1000.0, 800.0, 700.0], [1000.0, 800.0, 700.0]]}, "/re/0"),
    ({"re": [[1000.0, 0.0], [1000.0, 800.0]]}, "/re"), ({"re": [[1000.0, -5.0], [1000.0, 800.0]]}, "/re"),
], ids=["f_decreasing", "f_zero", "f_empty", "B_negative", "B_repeated", "rows", "columns", "re_zero_low_f",
        "re_negative_low_f"])
def test_reversible_table_checks(change, pointer):
    """The shape and the axes of a reversible table: law.table_invalid at the pointer of the offending entry; the real
    part must be > 0 in the lowest-frequency row, which the quasi-static problems read."""
    ss = {"model": "reversible", "mu_r_parallel": _table(**change), "mu_r_transverse": _table()}
    e = refused(design(C.object_law(**ss)))
    assert e.code == "law.table_invalid" and e.where == P + "/mu_r_parallel" + pointer, (e.code, e.where, str(e))


def test_a_negative_real_part_above_the_lowest_frequency_is_accepted():
    """Above a resonance mu' can be negative, with its loss: only the lowest-frequency row must have re > 0 (lossless
    data whose real part changes sign are refused: their interpolant passes through mu = 0)."""
    ss = {"model": "reversible",
          "mu_r_parallel": _table(re=[[1000.0, 800.0], [1000.0, -50.0]], im=[[0.0, 0.0], [0.0, 20.0]]),
          "mu_r_transverse": _table()}
    axmp.Design(copy.deepcopy(design(C.object_law(**ss)))).validate()


def test_reversible_data_with_other_models_are_refused():
    ss = reversible()
    ss["model"] = "secant"
    e = refused(design(C.object_law(**ss)))
    assert e.code == "law.not_applicable" and e.where.startswith(P + "/mu_r_"), (e.code, e.where, str(e))



def test_the_code_row():
    rows = {r["code"]: r for r in json.loads(_core.error_codes())}
    r = rows["law.small_signal_unmodelled"]
    assert r["kinds"] == ["warning"] and "em" in r["paths"] and r["status"] == "raised", r


SCHEMA = json.loads(_core.schema())


@pytest.mark.parametrize("model", ["differential", "secant"])
def test_the_schema_accepts_the_models(model):
    jsonschema.validate(design(C.object_law(model)), SCHEMA)


@pytest.mark.parametrize("ss", [{"model": "tangent"}, {"model": "secant", "frequency_Hz": 1}],
                         ids=["unknown_model", "unknown_key"])
def test_the_schema_refuses_what_the_parser_refuses(ss):
    doc = design(C.object_law(**ss))
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(doc, SCHEMA)
    refused(doc)


@pytest.mark.parametrize("kind", list(C.LAW_KINDS))
def test_small_signal_on_every_law_kind(kind):
    """bh.small_signal belongs to the material's own law of any kind: accepted and resolved, and the schema accepts it."""
    doc = design(C.kind_law(kind, model="secant"))
    axmp.Design(copy.deepcopy(doc)).validate()
    ss = resolved_bh(doc)["small_signal"]
    assert ss == {"model": "secant", "source": "given"}, ss
    jsonschema.validate(doc, SCHEMA)
    assert resolved_bh(design(C.kind_law(kind)))["small_signal"]["source"] == "default"


@pytest.mark.parametrize("where", ["member", "base"])
def test_small_signal_is_not_a_key_of_a_member_or_a_base(where):
    """Not on a member of a temperature family or on the base law of an effective curve (the parser's unknown-field
    error; the schema refuses it too)."""
    mat = C.kind_law("temperature" if where == "member" else "effective")
    target = mat["bh"]["curves"][0] if where == "member" else mat["bh"]["of_law"]
    target["small_signal"] = {"model": "secant"}
    doc = design(mat)
    e = refused(doc)
    assert "small_signal" in str(e) and "unknown field" in str(e), str(e)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(doc, SCHEMA)
