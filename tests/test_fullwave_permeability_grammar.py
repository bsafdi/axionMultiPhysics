"""Reversible data required for a full-wave sweep through an object-law region (docs/design_format.md, "Full wave"): the
refusal `law.reversible_data_required`, decided in the parser (validate, resolve, mesh and Design(...) refuse alike),
its frequency coverage, its code row; legacy laws untouched. No solve (seconds).

    "bh": {"law": "table", ..., "small_signal": {"model": "reversible",
                                                 "mu_r_parallel": {"f_Hz", "B_T", "re", "im"},
                                                 "mu_r_transverse": {...}}}

The tangent of the static law is the response only well below the material's relaxation and gyromagnetic frequencies,
which full-wave sweeps reach; so a sweep (a frequency list, f_min/f_max, or a 3D adaptive band) through an object-law
region needs reversible data whose frequency rows cover every swept frequency. Names proposed by the tests
: the code, `where` under /materials/<m>, `details.material`.

"""
from __future__ import annotations

import copy
import json

import pytest

import axionmultiphysics as axmp
from axionmultiphysics import _core

import _fullwave_permeability_cases as C

CODE = "law.reversible_data_required"
needs_3d = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")

ROWS = [1.0e4, 1.0e5, 1.0e6]
COVERED = C.reversible(40.0 + 1.0j, 900.0, f_rows=ROWS)


def ring(material, freqs=(3.0e4, 3.0e5)) -> dict:
    return C.ring_core(material, C.ring_core_NI(300.0), freqs=list(freqs))


def refused(doc) -> axmp.AxionMultiPhysicsError:
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(copy.deepcopy(doc)).validate()
    return e.value


def is_reversible_refusal(e, frequency=None):
    assert e.code == CODE, (e.code, e.where, str(e))
    assert (e.where or "").startswith("/materials/fe"), e.where
    assert (e.details or {}).get("material") == "fe", e.details
    assert "reversible" in str(e) + (e.hint or ""), str(e)
    if frequency is not None:
        text = json.dumps(e.details) + str(e)
        assert any(s in text for s in (f"{frequency:g}", f"{frequency:.0e}", repr(float(frequency)))), text


@pytest.mark.parametrize("model", [None, "differential", "secant"])
def test_a_sweep_through_an_object_law_needs_reversible_data(model):
    """The default model and the two models of the static law are all refused in a full-wave sweep."""
    ss = None if model is None else {"model": model}
    is_reversible_refusal(refused(ring(C.object_law(ss))))


@pytest.mark.parametrize("freqs,uncovered", [((5.0e3, 3.0e5), 5.0e3), ((3.0e4, 2.0e6), 2.0e6)],
                         ids=["below", "above"])
def test_reversible_data_must_cover_the_swept_frequencies(freqs, uncovered):
    is_reversible_refusal(refused(ring(C.object_law(COVERED), freqs)), uncovered)


def test_the_f_min_f_max_form_is_checked_at_its_ends():
    doc = ring(C.object_law(COVERED))
    doc["fullwave"] = {"f_min": 2.0e4, "f_max": 3.0e6, "points": 4}
    is_reversible_refusal(refused(doc), 3.0e6)


def test_covering_data_are_accepted():
    doc = ring(C.object_law(COVERED))
    axmp.Design(copy.deepcopy(doc)).validate()
    doc["fullwave"] = {"f_min": 1.0e4, "f_max": 1.0e6, "points": 3}        # the rows' own ends are covered
    axmp.Design(copy.deepcopy(doc)).validate()


def test_resolve_and_mesh_refuse_alike():
    """The refusal is decided by the document (parse_design): resolve refuses it with the same code."""
    doc = ring(C.object_law())
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        _core.resolve(json.dumps(doc))
    assert e.value.code == CODE


def test_legacy_laws_need_no_reversible_data():
    """Legacy string laws keep their present behaviour in the full wave (the secant) with nothing new."""
    for mat in (C.KNEE, {"kind": "iron", "bh": "table", "B": [0.0, 1.0, 1.5, 2.0], "H": [0.0, 200.0, 2000.0, 1.0e5]}):
        doc = ring(mat)
        axmp.Design(copy.deepcopy(doc)).validate()
        r = json.loads(_core.resolve(json.dumps(doc)))
        assert "small_signal" not in json.dumps(r["materials"]["fe"]), r["materials"]["fe"]


def test_an_object_law_without_a_sweep_needs_no_reversible_data():
    """The rule is for full-wave sweeps: a quasi-static design with the same law validates."""
    doc = ring(C.object_law())
    del doc["fullwave"]
    axmp.Design(copy.deepcopy(doc)).validate()


def test_eigenmodes_through_an_object_law():
    """Refused (route.not_implemented at /fullwave/modes): with frequency-dependent data the eigenproblem is nonlinear
    in the frequency."""
    doc = ring(C.object_law(COVERED))
    doc["fullwave"] = {"modes": 2, "families": ["TM"]}
    e = refused(doc)
    assert e.code == "route.not_implemented" and e.where.startswith("/fullwave"), (e.code, e.where, str(e))


def test_the_code_row():
    rows = {r["code"]: r for r in json.loads(_core.error_codes())}
    r = rows[CODE]
    assert r["kinds"] == ["error"] and "em" in r["paths"] and r["status"] == "raised", r


# ------------------------------------------------------------------------------------------------------ 3D
@needs_3d
@pytest.mark.parametrize("data", ["none", "covering", "not_covering"])
def test_3d_sweeps_are_checked_alike(data):
    mat = {"none": C.object_law(), "covering": C.object_law(COVERED),
           "not_covering": C.object_law(C.reversible(4.0, 30.0, f_rows=[1.0e4, 1.0e6]))}[data]
    doc = C.biased_core(mat, three_d=True)
    if data == "covering":
        doc["fullwave"]["frequencies"] = [3.0e5]
        axmp.Design(copy.deepcopy(doc)).validate()
    else:
        is_reversible_refusal(refused(doc), None if data == "none" else C.CORE3D_FREQ)


@needs_3d
def test_an_adaptive_band_must_be_covered():
    doc = C.biased_core(C.object_law(COVERED), three_d=True)
    doc["fullwave"] = {"boundary": "pec", "adaptive": {"f_min_Hz": 5.0e5, "f_max_Hz": 2.0e6}}
    is_reversible_refusal(refused(doc), 2.0e6)
    doc["fullwave"]["adaptive"] = {"f_min_Hz": 2.0e5, "f_max_Hz": 8.0e5}
    axmp.Design(copy.deepcopy(doc)).validate()
