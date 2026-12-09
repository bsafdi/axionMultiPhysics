"""The process-wide cache of constructed magnetic laws and the construction time of an effective curve
(docs/design_format.md, "Effective curves"): a law is built once per distinct set of inputs, so that validate then solve,
the COMSOL export (one parse per iron material) and a perturbation of another parameter do not pay a construction
again; a changed input is a new law; an effective curve reports how long its construction took.
"""
from __future__ import annotations

import copy
import json
import time

from axionmultiphysics import _core

MU0 = 1.25663706212e-6
H13 = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1e3, 1e4, 1e5]
MS, A = 2.0 / MU0, 2.0 / MU0 / (1e4 - 1)
TABLE = {"law": "table", "H_A_m": H13, "B_T": [MU0 * (h + MS * h / (A + h)) for h in H13]}
EFFECTIVE = {"law": "effective", "method": "first_harmonic", "sinusoidal": "H", "of_law": TABLE}


def design(bh, **extra):
    d = {"schema": "axionmultiphysics.design/1", "name": "cache", "materials": {"steel": {"kind": "iron", "bh": bh}},
         "regions": [{"name": "core", "shape": {"rect": {"r": [0.0, 0.1], "z": [-0.05, 0.05]}}, "material": "steel"}]}
    d.update(extra)
    return d


def report(doc, B=()):
    return json.loads(_core.material_report(json.dumps(doc), "steel", list(B)))


def test_a_second_parse_of_the_same_law_is_instant_and_the_same_law():
    """An effective curve of a table takes about a second to construct; the second parse of the same document (a report,
    then a validate, then another report with other evaluation points) costs a small fraction of it and gives the same
    values (the same object)."""
    bh = copy.deepcopy(EFFECTIVE)
    bh["of_law"] = dict(TABLE, B_T=[b * 0.97 for b in TABLE["B_T"]], source="cache test, first")  # a law no other test builds
    doc = design(bh)
    t0 = time.time()
    first = report(doc, [0.5, 1.5])
    t_first = time.time() - t0
    t0 = time.time()
    second = report(doc, [0.5, 1.5])
    t_second = time.time() - t0
    t0 = time.time()
    assert json.loads(_core.validate(json.dumps(doc)))["ok"] is True
    t_validate = time.time() - t0
    assert "construction_seconds" not in first["law"]["details"]  # a report is deterministic: no timing in it
    assert t_first > 0.2, t_first
    assert t_second < 0.2 * t_first + 0.05 and t_validate < 0.2 * t_first + 0.05, (t_first, t_second, t_validate)
    assert second["evaluated"] == first["evaluated"] and second["sample"] == first["sample"]


def test_a_changed_input_is_a_new_law():
    """The key holds every input: another table row, another method, another source text give laws of their own."""
    base = copy.deepcopy(EFFECTIVE)
    a = report(design(base), [1.0])
    other_method = dict(base, method="simple_energy")
    b = report(design(other_method), [1.0])
    assert a["evaluated"]["H_A_m"] != b["evaluated"]["H_A_m"]
    changed = copy.deepcopy(base)
    changed["of_law"]["B_T"] = list(changed["of_law"]["B_T"])
    changed["of_law"]["B_T"][-1] *= 1.001
    c = report(design(changed), [2.5])
    d = report(design(base), [2.5])
    assert c["evaluated"]["H_A_m"] != d["evaluated"]["H_A_m"]
    s = report(design(dict(base, source="another text")), [1.0])
    assert s["law"]["details"]["source"] == "another text" and a["law"]["details"]["source"] == ""


def test_the_cache_is_bounded_and_keeps_answering():
    """More distinct laws than the cache holds (64) all construct and answer; the first is built again, with the same values."""
    docs = [design({"law": "expression", "of": ["B_mag"], "gives": "H_A_m", "expr": f"{300 + k}*B_mag",
                    "range": {"B_mag": [0, 2.0]}}) for k in range(70)]
    first = [report(d, [1.0])["evaluated"]["H_A_m"][0] for d in docs]
    again = [report(d, [1.0])["evaluated"]["H_A_m"][0] for d in docs]
    assert first == again and abs(first[0] - 300.0) < 1e-9


def test_two_resolves_of_the_same_file_are_byte_identical(tmp_path):
    """The first resolve constructs an effective curve, the second takes it from the cache; a resolve in another process
    constructs it again. The three outputs are the same bytes: no timing is in the summary of a law."""
    import os
    import subprocess

    doc = design(copy.deepcopy(EFFECTIVE))
    path = tmp_path / "d.json"
    path.write_text(json.dumps(doc))
    a = _core.resolve(json.dumps(doc))
    b = _core.resolve(json.dumps(doc))
    assert a == b
    exe = os.environ.get("AXMP_EXE") or os.environ.get("AXMP_BIN")
    if exe:
        out = [subprocess.run([exe, "resolve", str(path)], capture_output=True, text=True, check=True).stdout for _ in range(2)]
        assert out[0] == out[1] and json.loads(out[0])["materials"]["steel"]["bh"] == json.loads(a)["materials"]["steel"]["bh"]


def test_a_slow_construction_is_a_finding_with_its_time(tmp_path):
    """law.construction_slow: absent under the default budget (10 s), present, with the time and the budget in its details,
    when the test-only budget AXMP_LAW_CONSTRUCTION_BUDGET_S is below the construction time (a fresh process each: the
    cache is per process)."""
    import os
    import subprocess

    exe = os.environ.get("AXMP_EXE") or os.environ.get("AXMP_BIN")
    if not exe:
        import pytest

        pytest.skip("needs the axmp executable")
    path = tmp_path / "d.json"
    path.write_text(json.dumps(design(copy.deepcopy(EFFECTIVE))))

    def findings(budget):
        env = dict(os.environ)
        env.pop("AXMP_LAW_CONSTRUCTION_BUDGET_S", None)
        if budget is not None:
            env["AXMP_LAW_CONSTRUCTION_BUDGET_S"] = budget
        r = subprocess.run([exe, "validate", str(path)], capture_output=True, text=True, env=env)
        return json.loads(r.stdout).get("findings", [])

    assert not [f for f in findings(None) if f["code"] == "law.construction_slow"]
    slow = [f for f in findings("0") if f["code"] == "law.construction_slow"]
    assert len(slow) == 1 and slow[0]["kind"] == "warning" and slow[0]["where"] == "/materials/steel/bh", slow
    assert slow[0]["details"]["construction_seconds"] > 0 and slow[0]["details"]["budget_seconds"] == 0
