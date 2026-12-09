"""Checks and consumers of a background field with a nonlinear magnetic law in the axisymmetric engine
(docs/design_format.md, "Background field" and "Nonlinear iron in a background field"), beyond
tests/test_background_nonlinear_axi.py:

* the edge of a grid inside magnetic material is decided on the material, per element and per face, whatever the
  regions are called (the background jumps to zero there: a current sheet inside the material);
* magnetic material wholly outside a grid sees no background, and says so;
* the critical-state analysis is refused with a background and a nonlinear law (it linearizes iron and does not drive
  magnetic regions by a background);
* every optimizer entry point keeps the refusal's code for a quantity built from the undefined stored energy, and
  stops at the first evaluation;
* adaptive refinement watches the reaction's secant form in place of W_mag, and does not report convergence when no
  watched quantity is nonzero;
* the two indicators: the cancellation indicator is weighted by the cancelled fraction and evaluated per element patch
  over every solved element (the unnamed air included), shielded patches only; the curl-free indicator compares with the quietest named
  non-magnetic region; both write their values to static.poloidal.background_checks.

References: the sheet nu_vac B_t at a cut and the uniform background tabulated on a grid are exact; the cases of the
indicators were measured against references stated with each test (finer meshes, finer grids).
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

import axionmultiphysics as axmp
from axionmultiphysics import _mcp_worker, global_opt

import _axi_background_cases as C

ROOT = Path(__file__).resolve().parents[1]
MU0 = C.MU0
ENERGY_UNDEFINED = "static.energy_undefined"
GRID_EDGE = "background.grid_edge_in_magnetic_region"
OUTSIDE_GRID = "background.magnetic_region_outside_grid"
CANCELLATION = "background.cancellation"
NOT_CURL_FREE = "background.not_curl_free"


def solve(doc, tmp_path, name):
    return axmp.Design(doc).solve(workdir=str(tmp_path / name), verbose=0)


def codes(res) -> list[str]:
    return [f.get("code") for f in res.data.get("findings", [])]


def the_finding(res, code: str) -> dict:
    found = [f for f in res.data.get("findings", []) if f.get("code") == code]
    assert len(found) == 1, (code, res.data.get("findings"))
    return found[0]


# ------------------------------------------------------------------------------------------------ the grid's edge
def _edge_pair(inner: str, outer: str) -> dict:
    """The grid-edge case (a uniform 0.1 T tabulated to r = 0.3 m) with the ring split at the edge into two regions."""
    d = C.finding_design("grid_edge", "knee")
    g = d["regions"][0]
    g.update(name="ring_in", material=inner, shape={"rect": {"r": [0.2, 0.3], "z": [-0.05, 0.05]}})
    g2 = copy.deepcopy(g)
    g2.update(name="ring_out", material=outer, shape={"rect": {"r": [0.3, 0.4], "z": [-0.05, 0.05]}})
    d["regions"].append(g2)
    return d


@pytest.mark.parametrize("inner, outer", [("knee", "knee"), ("knee", "lin"), ("lin", "knee")])
def test_grid_edge_between_two_regions_with_a_law_is_refused(tmp_path, inner, outer):
    """The edge runs along the interface of two regions: no element straddles it, and no region has points on both
    sides, yet the background jumps to zero inside magnetic material (unrefused, the field reverses there: B_z = +1.9 T
    and -1.9 T on the two sides in a 0.1 T background, measured by the reviewers)."""
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        solve(_edge_pair(inner, outer), tmp_path, "pair")
    assert e.value.code == GRID_EDGE and e.value.where == "/background", (e.value.code, str(e.value))
    assert "'ring_in'" in str(e.value) and "'ring_out'" in str(e.value), str(e.value)
    regions = {r["region"]: r for r in e.value.details["regions"]}
    assert set(regions) == {"ring_in", "ring_out"}
    for r in regions.values():  # the tangential background at the cut, from inside: the tabulated 0.1 T
        assert r["tangential_B_T"] == pytest.approx(0.1, rel=1e-9)
        assert r["sheet_current_A_per_m"] == pytest.approx(0.1 / MU0, rel=1e-9)


def test_grid_edge_between_two_linear_regions_is_a_finding(tmp_path):
    res = solve(_edge_pair("lin", "lin"), tmp_path, "lin_pair")
    f = the_finding(res, GRID_EDGE)
    assert f["kind"] == "warning" and f["where"] == "/background"
    assert sorted(r["region"] for r in f["details"]["regions"]) == ["ring_in", "ring_out"]
    # the cut makes both rings keep the surface form of their forces: findings of kind info (not in warnings)
    assert codes(res) == [GRID_EDGE, "forces.surface_form", "forces.surface_form"]
    assert {f["kind"] for f in res.data["findings"] if f["code"] == "forces.surface_form"} == {"info"}
    assert not any(w.startswith(GRID_EDGE) for w in res.data["warnings"])   # a linear design: findings only


def test_one_region_in_two_pieces_across_the_edge_is_not_refused(tmp_path):
    """One region made of two separate rings, one inside the grid and one wholly outside: no cut lies in magnetic
    material. The outer ring sees no background, which a finding says (mirrored to warnings: a law is present)."""
    d = C.finding_design("grid_edge", "knee")
    d["regions"][0]["shape"] = {"union": [{"rect": {"r": [0.1, 0.2], "z": [-0.05, 0.05]}},
                                          {"rect": {"r": [0.35, 0.45], "z": [-0.05, 0.05]}}]}
    res = solve(d, tmp_path, "two_pieces")
    assert GRID_EDGE not in codes(res)
    f = the_finding(res, OUTSIDE_GRID)
    assert f["kind"] == "warning" and f["where"] == "/background" and f["details"]["regions"] == ["ring"], f
    assert "'ring' (a part of it; the rest lies inside the grid)" in f["error"], f["error"]
    assert any(w.startswith(OUTSIDE_GRID + ": ") for w in res.data["warnings"]), res.data["warnings"]


def test_linear_material_outside_the_grid_is_a_finding_only(tmp_path):
    """A linear region wholly outside the grid: a finding in `findings` only (a design that solves as it did); the
    existing warning about windings outside the grid is unchanged."""
    d = C.finding_design("outside")
    d["materials"]["lin"] = {"kind": "linear", "mu_r": 100.0}
    d["regions"][0]["material"] = "lin"
    res = solve(d, tmp_path, "outside_lin")
    f = the_finding(res, OUTSIDE_GRID)
    assert f["details"]["regions"] == ["ring"]
    assert "'ring' (all of it)" in f["error"], f["error"]
    # the ring's force layer is squeezed between the grid's edge and the winding (1.2 element heights; forces.*
    # findings belong to the force post-processing)
    assert [c for c in codes(res) if not c.startswith("forces.")] == [OUTSIDE_GRID]
    assert not any(w.startswith(OUTSIDE_GRID) for w in res.data["warnings"]), res.data["warnings"]


# ------------------------------------------------------------------------------------------------ critical state
def test_critical_state_with_a_background_and_a_law_is_refused(tmp_path):
    """The critical-state analysis linearizes iron at mu_r and does not drive magnetic regions by a background; with
    a nonlinear law it would disagree with the static solve. Refused (coded) when the document is parsed: by
    `Design(...)` and validate as by a solve (the document decides it, so the refusal moved from the solve to
    parse_design, a declared change), and nothing is meshed."""
    d = json.loads((ROOT / "tests" / "g0" / "designs" / "hts_iron_axi.json").read_text())
    d["regions"] = [g for g in d["regions"] if g["name"] != "lin_ring"]   # the iron ring only
    d["background"] = {"type": "uniform", "Bz": 0.5}
    for attempt in (lambda: axmp.Design(d).validate(), lambda: solve(d, tmp_path, "hts")):
        with pytest.raises(axmp.AxionMultiPhysicsError) as e:
            attempt()
        assert e.value.code == "route.not_implemented" and e.value.where == "/hts", (e.value.code, str(e.value))
    assert not list((tmp_path / "hts").glob("*.msh")) if (tmp_path / "hts").exists() else True


# ------------------------------------------------------------------------------------------------ optimizers
def _parametric_sphere(benchmark: bool = False) -> dict:
    d = C.sphere_design("knee", 1.0, 0.02)
    d["parameters"] = {"R": 0.1}
    sh = d["regions"][0]["shape"]["contour"]
    sh["start"] = [0.0, "-R"]
    sh["segments"][0]["ellipse"]["axes"] = ["R", "R"]
    sh["segments"][1]["line"] = [0.0, "-R"]
    if benchmark:
        d["benchmarks"] = ["optimistic"]
    return d


@pytest.fixture
def count_solves(monkeypatch):
    n = {"solves": 0}
    real = axmp.Design.solve

    def counting(self, *a, **k):
        n["solves"] += 1
        return real(self, *a, **k)

    monkeypatch.setattr(axmp.Design, "solve", counting)
    return n


@pytest.mark.parametrize("metric", ["cost", "W"])
def test_mcp_optimize_stops_at_the_first_evaluation_with_the_code(tmp_path, count_solves, metric):
    job = {"design": _parametric_sphere(benchmark=True), "free": {"R": [0.08, 0.12]}, "metric": metric,
           "benchmark": "optimistic", "max_evals": 4, "workdir": str(tmp_path / "opt")}
    with pytest.raises(ValueError) as e:
        _mcp_worker.job_optimize(job)
    assert getattr(e.value, "code", None) == ENERGY_UNDEFINED, e.value
    assert count_solves["solves"] == 1
    from axionmultiphysics._error_payload import error_payload
    assert error_payload(e.value)["code"] == ENERGY_UNDEFINED


@pytest.mark.parametrize("objective", ["W_mag", "cost"])
def test_gradient_optimize_keeps_the_code(tmp_path, objective):
    with pytest.raises(Exception) as e:
        axmp.Design(_parametric_sphere(benchmark=True)).optimize(objective=objective, params={"R": (0.08, 0.12)},
                                                               gradient="fd_remesh", max_iter=2,
                                                               workdir=tmp_path / objective, verbose=0)
    assert getattr(e.value, "code", None) == ENERGY_UNDEFINED, (type(e.value), e.value)


def test_gradient_optimize_keeps_its_error_type_for_other_codes(tmp_path, monkeypatch):
    """A starting design that fails with another code (here a tangled mesh) still raises RuntimeError, as callers that
    catch it expect; the code is attached to it."""
    from axionmultiphysics import _core

    def failing(self, *a, **k):
        e = _core.AxionMultiPhysicsError("a tangled element. Hint: refine the mesh")
        e.code = "mesh.tangled"
        raise e

    monkeypatch.setattr(axmp.Design, "solve", failing)
    with pytest.raises(RuntimeError) as e:
        axmp.Design(_parametric_sphere()).optimize(objective="Psi", params={"R": (0.08, 0.12)}, gradient="fd_remesh",
                                                   max_iter=2, workdir=tmp_path / "o", verbose=0)
    assert getattr(e.value, "code", None) == "mesh.tangled"


def test_global_optimize_keeps_the_code(tmp_path):
    with pytest.raises(ValueError) as e:
        axmp.optimize(axmp.Design(_parametric_sphere()), method="global", objective="W_mag",
                      params={"R": (0.08, 0.12)}, popsize=2, maxiter=1, polish=False, workdir=tmp_path / "g",
                      verbose=0)
    assert getattr(e.value, "code", None) == ENERGY_UNDEFINED, (type(e.value), e.value)
    assert isinstance(e.value, global_opt._ConfigError)


# ------------------------------------------------------------------------------------------------ adaptive refinement
def test_adapt_watches_the_secant_form_in_place_of_W_mag(tmp_path):
    """A design without a pickup has Psi = L_p = 0: with W_mag dropped nothing would hold the loop (it reported
    convergence after one refinement). The reaction's secant form holds it; it changes between cycles."""
    d = C.sphere_design("knee", 1.0, 0.02)
    d["mesh"]["adapt"] = {"cycles": 2}
    ad = solve(d, tmp_path, "adapt").data["adapt"]
    assert ad["watch"] == ["Psi", "L_p", "reaction_secant_form"], ad["watch"]
    assert all(row["reaction_secant_form_J"] > 0 for row in ad["history"])
    changes = [row["max_relative_change"] for row in ad["history"][1:]]
    assert changes and all(math.isfinite(c) and c > 0 for c in changes), changes
    assert "reason" not in ad


def test_adapt_with_nothing_to_converge_does_not_report_convergence(tmp_path):
    """A design with a background and a nonlinear law watching only quantities that are zero (no pickup:
    Psi = L_p = 0) cannot converge: the loop stops at the first comparison, `converged` is false, and the reason says
    so."""
    d = C.sphere_design("knee", 1.0, 0.02)
    d["mesh"]["adapt"] = {"cycles": 3, "watch": ["Psi", "L_p"]}
    res = solve(d, tmp_path, "adapt_zero")
    ad = res.data["adapt"]
    assert ad["converged"] is False
    assert "nothing to converge" in ad["reason"], ad
    # the infinite change is written as null, as for a watched loss factor without surfaces
    assert len(ad["history"]) == 2 and ad["history"][1]["max_relative_change"] is None
    assert any("nothing to converge" in w for w in res.data["warnings"]), res.data["warnings"]


def test_adapt_without_a_background_keeps_its_stopping_test(tmp_path):
    """A design without a background whose watched quantity is zero (no pickup, `watch: ["Psi"]`) behaves as before:
    the change is 0, so the loop reports convergence after one refinement, with no reason and no warning. Only a
    design whose stored energy is not defined is told that nothing can converge."""
    d = C.sphere_design("knee", 1.0, 0.02)
    d.pop("background")
    d["regions"].append({"name": "coil", "shape": {"rect": {"r": [0.2, 0.22], "z": [-0.1, 0.1]}}, "material": "winding"})
    d["windings"] = [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 1e5}]
    d["mesh"]["adapt"] = {"cycles": 3, "watch": ["Psi"]}
    res = solve(d, tmp_path, "adapt_nobg")
    ad = res.data["adapt"]
    assert ad["converged"] is True and "reason" not in ad, ad
    assert [row.get("max_relative_change") for row in ad["history"]] == [None, 0.0]
    assert not any("adaptive" in w for w in res.data["warnings"]), res.data["warnings"]
    assert "findings" not in res.data


# ------------------------------------------------------------------------------------------------ the indicators
def test_background_checks_are_always_reported(tmp_path):
    """The values of both indicators are in the results whether or not they fire. The knee sphere in a uniform
    background: the interpolant of A_bg = B0 r / 2 is exact (no cancellation error) and a uniform field is curl-free
    (round-off); no non-magnetic region is named, so the reference field is the ball's (2.332 T inside)."""
    res = solve(C.sphere_design("knee", 1.0, 0.02), tmp_path, "sphere")
    bc = res.data["static"]["poloidal"]["background_checks"]
    assert bc["threshold"] == 0.01
    assert bc["cancellation"]["max"] < 1e-10
    nc = bc["not_curl_free"]
    assert nc["reference_field_T"] == pytest.approx(2.332, rel=1e-3)
    assert "no non-magnetic region is named" in nc["reference"] and nc["reference_region"] == "ball"
    (ball,) = nc["regions"]
    assert ball["region"] == "ball" and ball["evaluated"] is True and ball["field_T"] < 1e-10 * 2.332
    assert ball["reference_region"] == "ball"


def _thin_shell(order: int, h: float, thickness: float) -> dict:
    d = C.finding_design("cancellation", "gradient")
    d["mesh"]["order"] = order
    sh = d["regions"][0]
    sh["mesh_size"] = sh["surface_size"] = h
    a = 0.2 - thickness
    sh["shape"]["difference"][1]["contour"]["start"] = [0.0, -a]
    sh["shape"]["difference"][1]["contour"]["segments"][0]["ellipse"]["axes"] = [a, a]
    sh["shape"]["difference"][1]["contour"]["segments"][1]["line"] = [0.0, -a]
    d["regions"] = [sh]   # no named cavity
    return d


def test_a_region_one_element_across_is_reported_as_not_evaluated(tmp_path):
    """At order 1 with one element across the wall no shape function lies wholly inside the region: the curl-free
    check cannot test it, and says so instead of passing silently."""
    res = solve(_thin_shell(1, 0.01, 0.004), tmp_path, "thin")
    (shell,) = res.data["static"]["poloidal"]["background_checks"]["not_curl_free"]["regions"]
    assert shell["region"] == "shield" and shell["evaluated"] is False, shell


def _open_shield(order: int, bore: bool) -> dict:
    """An open-ended cylindrical shield (r 0.18-0.2 m, |z| <= 0.4 m, knee mu_r 1e4) in a harmonic background
    (l = 1, 2, 3 on an exact Hermite grid), shielding about 16 at the centre."""
    regs = [{"name": "shield", "shape": {"rect": {"r": [0.18, 0.2], "z": [-0.4, 0.4]}}, "material": "shield",
             "mesh_size": 0.01, "surface_size": 0.01}]
    if bore:
        regs.append({"name": "bore", "shape": {"rect": {"r": [0.0, 0.1], "z": [-0.1, 0.1]}}, "material": "vacuum",
                     "mesh_size": 0.05})
    d = {"schema": "axionmultiphysics.design/1", "name": "open_shield",
         "materials": {"shield": {"kind": "iron", "bh": "knee", "mu_r": 1e4, "B_sat": 2.0}}, "regions": regs,
         "mesh": {"order": order, "size": 0.05, "surface_size": 0.01, "domain_radius": 0.75},
         "background": C.harmonic_grid({1: 0.01, 2: 0.02, 3: 0.05}, [0.05 * i for i in range(17)],
                                       [-0.8 + 0.05 * i for i in range(33)])}
    return d


def test_cancellation_is_seen_in_the_unnamed_air(tmp_path):
    """The bore of an open shield is unnamed air: the indicator covers it. At order 1 (0.05 m in vacuum) the bore
    field errs by 0.8 % to 61 % against an order-2 reference with 2.5 mm / 12.5 mm meshes (measured by the reviewers);
    the indicator's largest patch value is 0.97, in the unnamed vacuum near the shield's inner face."""
    res = solve(_open_shield(1, bore=False), tmp_path, "open")
    f = the_finding(res, CANCELLATION)
    assert f["details"]["region"] is None and f["details"]["max"] > 0.1, f["details"]
    assert 0.0 < f["details"]["r_m"] < 0.2 and abs(f["details"]["z_m"]) < 0.4
    assert "unnamed vacuum" in f["error"]


def _core_in_coil(mesh: dict) -> dict:
    """The 3D test's core (r 0-0.06 m, |z| <= 0.1 m, knee mu_r 1000, B_sat 2 T) in the tabulated vacuum field of its
    solenoid (r 0.16-0.18 m, |z| <= 0.2 m, 6.27e5 A), whose volume is the region 'coil' (a winding without current), and
    a superconducting ring (r 0.08-0.09 m, |z| <= 0.01 m)."""
    return {"schema": "axionmultiphysics.design/1", "name": "core_in_coil",
            "materials": {"fe": {"kind": "iron", "bh": "knee", "mu_r": 1000.0, "B_sat": 2.0}},
            "regions": [{"name": "core", "shape": {"rect": {"r": [0.0, 0.06], "z": [-0.1, 0.1]}}, "material": "fe"},
                        {"name": "coil", "shape": {"rect": {"r": [0.16, 0.18], "z": [-0.2, 0.2]}},
                         "material": "winding"},
                        {"name": "ring", "shape": {"rect": {"r": [0.08, 0.09], "z": [-0.01, 0.01]}}, "material": "nb"}],
            "windings": [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 0.0}],
            "background": C.winding_grid([0.16, 0.18], [-0.2, 0.2], 6.27e5, 0.01, 0.8),
            "mesh": dict({"size": 0.05, "surface_size": 0.01, "domain_radius": 0.75}, **mesh)}


@pytest.mark.parametrize("variant", ["order1", "order1_fine", "order2", "ring_order1"])
def test_cancellation_is_quiet_where_nothing_is_shielded(tmp_path, variant):
    """Inside a winding whose field is the tabulated background, the background carries its own curl and the iron's
    return field locally opposes it, but nothing there is shielded (|B_tot| is not below half |B_bg|): the indicator
    counts shielded patches only and stays quiet in the coil. Without that condition it read 0.021, 0.035 and 0.0027
    in the coil of the core design (order 1, order 1 at half the surface size, order 2) and 0.032 in the coil of the
    equivalent-windings ring at order 1, and fired at order 1 (measured on main before the change)."""
    if variant == "ring_order1":
        _, d = C.equivalent_designs(0.01, "coax")
        d["mesh"]["order"] = 1
    else:
        d = _core_in_coil({"order1": {"order": 1}, "order1_fine": {"order": 1, "surface_size": 0.005},
                           "order2": {"order": 2}}[variant])
    res = solve(d, tmp_path, variant)
    by = {x["region"]: x["max"] for x in res.data["static"]["poloidal"]["background_checks"]["cancellation"]["regions"]}
    assert by.get("coil", 0.0) < 1e-2, by
    assert CANCELLATION not in codes(res), res.data.get("findings")


def _uniform_grid(edge: float, B0: float, h: float = 0.05) -> dict:
    r = [h * i for i in range(int(round(edge / h)) + 1)]
    z = [-edge + h * i for i in range(int(round(2 * edge / h)) + 1)]
    n = len(r) * len(z)
    return {"type": "grid", "r": r, "z": z, "Br": [0.0] * n, "Bz_grid": [B0] * n, "scale": 1.0,
            "interpolation": "hermite"}


@pytest.mark.parametrize("edge", [0.3, 0.4])
def test_no_cancellation_at_a_grid_edge_in_the_air(tmp_path, edge):
    """A uniform field tabulated on a grid that ends inside the meshed vacuum (the domain radius is 0.5 m): at the edge
    A_bg jumps to zero, which the interpolant spreads over one element, and outside the grid the total field is the
    reaction alone, so a patch there looked like a 100-200 % shielding error (2.03 at 0.3 m, 1.14 at 0.4 m, measured
    by the reviewers). Nothing is shielded: the patches that are not wholly inside the grid are left out, and the
    uniform field's interpolant is exact inside it (round-off)."""
    d = C.sphere_design("knee", 1.0, 0.01)
    d["background"] = _uniform_grid(edge, 0.5)
    res = solve(d, tmp_path, f"edge_{edge}")
    assert CANCELLATION not in codes(res), res.data.get("findings")
    assert res.data["static"]["poloidal"]["background_checks"]["cancellation"]["max"] < 1e-10


def _loop_grid(spacing: float) -> dict:
    """The vacuum field of a loop (radius 0.3 m at z = -1 m, 3e5 A) tabulated on a grid of the given spacing."""
    n = int(round(0.8 / spacing))
    r = [spacing * i for i in range(n + 1)]
    z = [-0.8 + spacing * i for i in range(2 * n + 1)]
    R, Z = np.meshgrid(np.array(r), np.array(z))
    Br, Bz = C.loop_field(0.3, -1.0, 3e5, R.ravel(), Z.ravel())
    return {"type": "grid", "r": r, "z": z, "Br": [float(v) for v in Br], "Bz_grid": [float(v) for v in Bz],
            "scale": 1.0, "interpolation": "hermite"}


@pytest.mark.parametrize("spacing, fires", [(0.05, False), (0.2, True)])
def test_curl_free_check_compares_with_the_named_quiet_region(tmp_path, spacing, fires):
    """The open shield in a loop's stray field, the bore named: the Hermite grid's curl (its interpolation error, not
    a physical current) acts inside the wall, and the shielded bore field changes by about the shielding factor times
    the background's own error in the wall. Measured by the reviewers against a 0.0125 m grid: the bore field changes
    by 4e-5 to 6e-4 at 0.05 m spacing and by 3.5 % to 7.7 % at 0.2 m. The check's scale against the bore's RMS field
    (0.76 mT): 0.5 % at 0.05 m (quiet) and 19 % at 0.2 m (fires); against the iron's own field it never fired."""
    d = _open_shield(2, bore=True)
    d["regions"][0]["mesh_size"] = d["regions"][0]["surface_size"] = 0.005
    d["regions"][1]["mesh_size"] = 0.0125
    d["mesh"].update(size=0.025, surface_size=0.005)
    d["background"] = _loop_grid(spacing)
    res = solve(d, tmp_path, f"loop_{spacing}")
    nc = res.data["static"]["poloidal"]["background_checks"]["not_curl_free"]
    assert nc["reference_field_T"] < 1e-3 and nc["reference_region"] == "bore"   # not the iron's (about 0.6 T)
    assert (NOT_CURL_FREE in codes(res)) is fires, nc
    if fires:
        f = the_finding(res, NOT_CURL_FREE)
        assert "'bore'" in f["error"] and f["details"]["regions"][0]["reference_region"] == "bore", f
