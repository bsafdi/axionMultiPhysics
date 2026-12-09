"""Consumers of a stored energy that is not defined (docs/design_format.md, "Nonlinear iron in a background field").

With a background field and a nonlinear magnetic law the stored energy is not defined, in both static engines: the
results hold `W_mag_J`, `g_factor` and the benchmarks' `W_mag_at_req_J` and `cost` present and null, never omitted (an
omitted key reads as 0.0). Every consumer of those numbers refuses explicitly with the code `static.energy_undefined`
or reports "not defined"; none reads the null as zero or fails with a type error. The consumers here are
engine-independent (they read results data), so they are tested on results documents of the shape each engine
writes, without a solve: the 2D engine writes the energy under `static.poloidal`, the 3D engine under `static`.
Results whose energy is defined behave as before (the last tests).

The adaptive loop's row and stopping test (cpp/src/adapt.cpp) are tested in cpp/tests/test_adapt_energy_undefined.cpp;
the 2D engine's refusals in tests/test_background_nonlinear_axi.py.
"""
from __future__ import annotations

import json
import types

import pytest

import axionmultiphysics as axmp
from axionmultiphysics import _core, _mcp_worker, convergence, global_opt
from axionmultiphysics.results import Results

ENERGY_UNDEFINED = "static.energy_undefined"
SYMMETRY = {2: "axisymmetric", 3: "3d"}  # results documents only: no design is built or solved here


def _data(dimension: int, defined: bool = False) -> dict:
    W = 1234.5 if defined else None
    bench = {"name": "optimistic", "Q": 2e7, "T_K": 0.01, "eta_A": 0.1, "F_req_SI": 1.6e-8, "F_over_F_req": 1e-11,
             "amplitude_scale": 562.0, "W_mag_at_req_J": (562.0 ** 2 * W) if defined else None, "B_max_at_req_T": 2000.0,
             "superconductor_surface_at_req_T": {}, "superconductor_surface_regular_at_req_T": {},
             "cost": {"total_MCHF": 15.2, "magnet_MCHF": 10.0, "cryostat_MCHF": 5.0, "iron_MCHF": 0.2} if defined else None}
    if not defined:
        bench["cost_note"] = ("not defined: the stored magnetic energy of a design with a background field and a "
                              "nonlinear magnetic law is not defined (static.energy_undefined)")
    static = ({"energy_J": W, "bodies": []} if dimension == 3 else
              {"poloidal": {"energy_J": W, "energy_quadratic_J": 1000.0, "bodies": [], "solver": {}}})
    if not defined:
        (static if dimension == 3 else static["poloidal"])["reaction_secant_form_J"] = 1000.0
    d = {"design": {"name": "synthetic", "symmetry": SYMMETRY[dimension]},
         "coupling": {"Psi_SI_H_T_m2": 1.88e-8, "Psi_natural_T_m3": 0.015, "L_p_H": 8.7e-7, "L_p_natural_m": 0.69,
                      "F_SI_T4_H2_m8": 1.65e-19, "F_natural_T4_m10": 1.04e-7, "W_mag_J": W,
                      "g_factor": 5.3 if defined else None, "device_radius_m": 0.21, "device_height_m": 0.31},
         "geometry": {"A_cold_m2": 0.5, "iron_mass_kg": 12.0},
         "fields": {"B_max_T": 3.7, "superconductor_surface_regular_T": {}},
         "benchmarks": [bench],
         "static": static,
         "mesh": {"elements": 100, "dofs": 200, "order": 2},
         "warnings": [],
         "checks": []}
    if not defined:
        d["findings"] = [{"kind": "warning", "code": ENERGY_UNDEFINED, "where": "/background",
                          "error": "the stored magnetic energy is not defined", "hint": ""}]
        d["warnings"] = [ENERGY_UNDEFINED + ": the stored magnetic energy is not defined"]
    return d


def _results(dimension: int, defined: bool = False) -> Results:
    r = Results.__new__(Results)
    r.data = _data(dimension, defined)
    r.design = types.SimpleNamespace(name="synthetic", doc={})
    r._model = None
    return r


DIMS = pytest.mark.parametrize("dimension", [2, 3])


# ------------------------------------------------------------------------------------------------- Results
@DIMS
def test_results_report_none(dimension):
    r = _results(dimension)
    assert r.W is None and r.g is None


@DIMS
def test_summary_says_not_defined(dimension):
    text = _results(dimension).summary()
    assert "W_mag    = not defined" in text, text
    assert "g        = not defined" in text, text
    line = [ln for ln in text.splitlines() if ln.strip().startswith("benchmark optimistic")]
    assert len(line) == 1, text
    assert "W_req = not defined" in line[0] and "cost = not defined" in line[0], line[0]
    assert "amplitude x562" in line[0], line[0]


# ------------------------------------------------------------------------------------------------- global_opt
@DIMS
@pytest.mark.parametrize("name", ["W_mag", "g_factor", "W_at_req", "cost", "cost_optimal", "cost:optimistic"])
def test_global_opt_refuses_quantities_of_the_energy(dimension, name):
    with pytest.raises(ValueError) as e:
        global_opt.quantity(_results(dimension), name)
    assert getattr(e.value, "code", None) == ENERGY_UNDEFINED, (name, type(e.value), e.value)
    assert "not defined" in str(e.value)


@DIMS
@pytest.mark.parametrize("name, value", [("Psi", 1.88e-8), ("L_p", 8.7e-7), ("F", 1.88e-8 ** 4 / 8.7e-7 ** 2),
                                         ("amplitude_scale", 562.0), ("F_over_F_req", 1e-11), ("B_peak", 3.7),
                                         ("B_peak_at_req", 2000.0), ("A_cold", 0.5), ("iron_mass", 12.0),
                                         ("device_radius", 0.21)])
def test_global_opt_other_quantities_are_unchanged(dimension, name, value):
    assert global_opt.quantity(_results(dimension), name) == pytest.approx(value)


@DIMS
def test_global_opt_with_a_defined_energy(dimension):
    r = _results(dimension, defined=True)
    assert global_opt.quantity(r, "W_mag") == 1234.5
    assert global_opt.quantity(r, "cost") == 15.2
    assert global_opt.quantity(r, "W_at_req") == pytest.approx(562.0 ** 2 * 1234.5)


# ------------------------------------------------------------------------------------------------- convergence
@DIMS
def test_convergence_skips_an_undefined_energy(dimension):
    q = convergence.default_quantities(_data(dimension))
    assert "W_mag_J" not in q
    assert q["L_p_H"] == 8.7e-7 and q["Psi_SI_H_T_m2"] == 1.88e-8
    assert convergence.default_quantities(_data(dimension, defined=True))["W_mag_J"] == 1234.5


@DIMS
def test_adapt_convergence_skips_an_undefined_energy(dimension):
    d = _data(dimension)
    d["adapt"] = {"converged": True, "watch": ["Psi", "L_p"],
                  "history": [{"cycle": k, "dofs": 1000 * 4 ** k, "elements": 500 * 4 ** k, "W_mag_J": None,
                               "L_p_H": 8.7e-7 * (1 + 0.01 / 4 ** k), "Psi_SI_H_T_m2": 1.88e-8 * (1 - 0.02 / 4 ** k),
                               "estimated_relative_error": 0.01 / 4 ** k} for k in range(3)]}
    out = convergence.adapt_convergence(d)
    assert "W_mag_J" not in out
    assert "L_p_H" in out and "Psi_SI_H_T_m2" in out


# ------------------------------------------------------------------------------------------------- MCP worker
@DIMS
@pytest.mark.parametrize("which", ["W", "cost", "cost_optimal", "minus_g"])
def test_mcp_metric_refuses_quantities_of_the_energy(dimension, which):
    with pytest.raises(ValueError) as e:
        _mcp_worker.metric(_results(dimension), which, "optimistic")
    assert getattr(e.value, "code", None) == ENERGY_UNDEFINED, (which, type(e.value), e.value)


@DIMS
def test_mcp_metric_with_a_defined_energy(dimension):
    r = _results(dimension, defined=True)
    assert _mcp_worker.metric(r, "cost", "optimistic") == 15.2
    assert _mcp_worker.metric(r, "W", "optimistic") == pytest.approx(562.0 ** 2 * 1234.5)


@DIMS
def test_mcp_sweep_rows_with_an_undefined_energy(dimension, monkeypatch, tmp_path):
    """The sweep job reports the energy and the cost of each row as None (it does not fail)."""
    monkeypatch.setattr(axmp.Design, "solve", lambda self, *a, **k: _results(dimension))
    monkeypatch.setattr(_mcp_worker, "progress", lambda *a, **k: None)
    doc = {"schema": "axionmultiphysics.design/1", "name": "s", "parameters": {"x": 1.0}, "regions": []}
    out = _mcp_worker.job_sweep({"design": doc, "benchmark": "optimistic", "values": [1.0, 2.0], "parameter": "x",
                                 "workdir": str(tmp_path)})
    assert out["ok"] is True and len(out["rows"]) == 2
    for row in out["rows"]:
        assert row["W_at_req_J"] is None and row["cost_MCHF"] is None and row["g"] is None, row
        assert row["Psi"] == 1.88e-8 and row["F_over_F_req"] == 1e-11


# ------------------------------------------------------------------------------------------------- the codes
NEW_CODES = {  # code: kinds (the EM column: raised for electromagnetic designs only)
    "background.grid_edge_in_magnetic_region": {"error", "deferred", "warning"},   # deferred: listed by validate
    "background.bilinear_grid": {"error", "warning"},
    "background.not_curl_free": {"warning"},
    "background.cancellation": {"warning"},
    ENERGY_UNDEFINED: {"error", "warning"},
    "background.magnetic_region_outside_grid": {"warning"},
}


def test_the_new_codes_are_registered():
    """Rows of the one code registry, with the EM path column (the codes an electromagnetic design raises);
    `status` "raised" (each is raised by this version)."""
    rows = {e["code"]: e for e in json.loads(_core.error_codes())}
    for code, kinds in NEW_CODES.items():
        assert code in rows, code
        row = rows[code]
        assert set(row["kinds"]) == kinds, (code, row)
        assert row["paths"] == ["em"], (code, row)
        assert row["status"] == "raised", (code, row)
