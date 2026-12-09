"""The 3D full wave's consumers that take one permeability per element or per material, with an object magnetic law
(the reversible data of bh.small_signal): each is covered, or refused or withheld by name (docs/design_format.md,
"Full wave" under "Tabulated B-H law").

* Eigenmodes (the cavity eigenproblem and its wall-loss permeability per element) are refused at parse with
  route.not_implemented: with data that depend on the frequency the eigenproblem is nonlinear in it.
* A PML layer stretches one complex scalar per element: a layer region of an object law is refused at parse.
* A Robin boundary group takes one permeability per material: a scattering group on an object-law region is refused
  when the sweep starts.
* The local error indicator takes one scalar reluctivity per element: its estimate is withheld, with the reason.
* Without a static field (rf_only) an object law takes its data at B = 0 (isotropic), so isotropic real data are the
  linear operator of the same permeability.

The designs are the TEM line between two plates of benchmarks/fw3d_robin_validation.py (an imported mesh, rf_only, one
rank, seconds) and the biased core of tests/_fullwave_permeability_cases.py. The 3D tests need the 3D engine (MPI
build).

And one axisymmetric case: the TE surface Gamma of a wall whose field side is saturated iron of a legacy law takes H
with the RF secant permeability of the solve (not the unbiased mu_r): the wire in a saturated sleeve has the vacuum
sleeve's Gamma (H = I / (2 pi rho) for any mu(rho)).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

import axionmultiphysics as axmp

import _fullwave_permeability_cases as C

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import fullwave_indicator as FWI  # noqa: E402  (the TEM line's designs)

needs_3d = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")

F_LINE = 1.0e8
ROWS = [1.0e7, 1.0e9]   # covering the sweep
# The same operator assembled two ways (one scalar per element, the object law's tensor at each point, here nu I with
# the same nu): identical matrices, so the solves agree to round-off.
TOL_SAME_OPERATOR = 1e-9


def _object(mu=4.0):
    return C.obj(mu, mu, f_rows=ROWS)


def _tem(wd, termination, material=None, region="field", freqs=(F_LINE,)):
    doc, _ = FWI.tem_design(wd, termination, 1, 0, list(freqs))
    if material is not None:
        doc["materials"]["fe"] = copy.deepcopy(material)
        for r in doc["regions"]:
            if r["name"] == region:
                r["material"] = "fe"
    return doc


@needs_3d
def test_3d_eigenmodes_through_an_object_law_are_refused():
    doc = C.biased_core(_object(), three_d=True)
    doc["fullwave"] = {"boundary": "pec", "modes": 2}
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(doc).validate()
    assert e.value.code == "route.not_implemented" and e.value.where == "/fullwave/modes", (e.value.code, e.value.where)
    assert "fe" in str(e.value) and "nonlinear" in str(e.value), str(e.value)


@needs_3d
def test_3d_pml_layer_of_an_object_law_is_refused(tmp_path):
    doc = _tem(tmp_path, "pml", _object(), region="pml")
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(doc).validate()
    assert e.value.code == "route.not_implemented", (e.value.code, str(e.value))
    assert e.value.where == "/fullwave/pml/0/regions/0" and (e.value.details or {}).get("material") == "fe", e.value.where
    # the same layer of a linear material validates
    axmp.Design(_tem(tmp_path / "linear", "pml", C.linear(4.0), region="pml")).validate()


def _robin_line(wd, case, material):
    """The TEM line with an object law or a linear material in one Robin role: "scattering" (the field region next to the
    matched end), "impedance" (the plates' wall material, finite sigma) or "sheet" (the resistive film across the line)."""
    import fw3d_robin_validation as robin
    if case == "scattering":
        return _tem(wd, "scattering", material)
    if case == "sheet":
        doc, _ = FWI.tem_design(wd, "scattering", 1, 0, [F_LINE], sheet=FWI.TEM_SHEET)
        doc["materials"]["film"] = dict(copy.deepcopy(material), sigma_S_m=FWI.TEM_SHEET["sigma"])
        return doc
    doc, _ = robin.build(wd, termination="pec", plates="impedance", nx=6, order=1)
    doc["fullwave"]["frequencies"] = [F_LINE]
    doc["materials"]["copper_ibc"] = dict(copy.deepcopy(material), sigma_S_m=robin.SIGMA_CU)
    return doc


@needs_3d
@pytest.mark.parametrize("case", ["scattering", "impedance", "sheet"])
def test_3d_robin_groups_of_an_object_law_take_its_zero_bias_data(tmp_path, case):
    """A Robin group made of an object law (impedance, sheet), or a scattering group on an object law's region without
    a static field (rf_only), takes the data at B = 0: isotropic real data mu_r 4 give the operator of a linear
    material of 4 (Z to round-off), and the results list the group."""
    obj = axmp.Design(_robin_line(tmp_path / "o", case, _object(4.0))).solve(tmp_path / "o" / "run", verbose=0).data
    lin = axmp.Design(_robin_line(tmp_path / "l", case, C.linear(4.0))).solve(tmp_path / "l" / "run", verbose=0).data
    zo, zl = C.Z(obj["fullwave"]["sweep"][0]), C.Z(lin["fullwave"]["sweep"][0])
    print(f"\n{case}: object law against linear {C.rel(zo, zl):.2e}")
    assert C.rel(zo, zl) < TOL_SAME_OPERATOR, (zo, zl)
    assert obj["fullwave"]["robin_object_law_groups"]["groups"], obj["fullwave"].get("robin_object_law_groups")
    assert "robin_object_law_groups" not in lin["fullwave"]


@needs_3d
def test_3d_cylindrical_scattering_group_next_to_an_object_law_is_refused(tmp_path):
    """The cylindrical absorbing condition needs a real permeability: a cylindrical scattering group on an object law's
    region is refused when the sweep starts, naming the group (with a static field a plane one is refused alike: the
    condition would need the bias tensor at the wall)."""
    import json as _json
    doc = _tem(tmp_path, "scattering", _object())
    info = Path(doc["mesh"]["info_file"])
    meta = _json.loads(info.read_text())
    for g in meta["boundary_groups"]:
        if g["name"] == "end":
            g.update(wave="cylindrical", center=[0.0, 0.0, 0.0], axis=[0.0, 0.0, 1.0])
    info.write_text(_json.dumps(meta))
    axmp.Design(copy.deepcopy(doc)).validate()   # decided by the mesh's boundary groups: at the solve
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(doc).solve(tmp_path / "run", verbose=0)
    assert e.value.code == "route.not_implemented", (e.value.code, str(e.value))
    assert "end (scattering)" in str(e.value) and "fe" in str(e.value), str(e.value)


@needs_3d
def test_3d_rf_only_object_law_takes_its_zero_bias_data_and_withholds_the_indicator(tmp_path):
    """rf_only: no static field, so the data at B = 0; isotropic real data mu_r 4 give the operator of a linear fill of
    4: Z equal to round-off. The error indicator's estimate is withheld for the object law, and evaluated for the
    linear fill."""
    obj = axmp.Design(_tem(tmp_path / "o", "pec", _object(4.0))).solve(tmp_path / "o", verbose=0).data
    lin = axmp.Design(_tem(tmp_path / "l", "pec", C.linear(4.0))).solve(tmp_path / "l", verbose=0).data
    ro, rl = obj["fullwave"]["sweep"][0], lin["fullwave"]["sweep"][0]
    assert C.rel(C.Z(ro), C.Z(rl)) < TOL_SAME_OPERATOR, (C.Z(ro), C.Z(rl))
    ss = obj["fullwave"]["small_signal"]["fe"]
    assert ss["model"] == "reversible" and ss["static_field"].startswith("none") and ss["max_bias_T"] == 0.0, ss
    assert "small_signal" not in lin["fullwave"]
    assert "object magnetic law" in ro["error_indicator"]["withheld"], ro["error_indicator"]
    assert "estimated_relative_error" not in ro["error_indicator"]
    assert rl["error_indicator"]["estimated_relative_error"] > 0, rl["error_indicator"]


# Straight-wire model error of the wire's Gamma against the vacuum sleeve's (the full-wave sleeve tests measured 1.06e-2
# for a linear sleeve of mu_r 30); with the unbiased mu_r (1000) instead of the secant (about 80 here) H at the wall
# would be (80/1000)^2 of it.
TOL_SLEEVE_GAMMA = 0.1


def test_te_gamma_on_saturated_legacy_iron_takes_the_secant(tmp_path):
    NI = C.sleeve_NI(2.0e4)   # the knee (mu_r 1000, B_sat 2 T) saturates above 1.6e3 A/m: B about 2.02 T
    rows = {}
    for name, mat in (("knee", C.KNEE), ("vacuum", C.VACUUM)):
        r = axmp.Design(C.sleeve(mat, NI, freqs=[1.0e5])).solve(tmp_path / name, verbose=0)
        rows[name] = C.rows(r)[0]
    g, g0 = rows["knee"]["surface_Gamma"]["wire"], rows["vacuum"]["surface_Gamma"]["wire"]
    assert C.rel(g, g0) < TOL_SLEEVE_GAMMA, (g, g0)


def test_data_are_held_beyond_their_last_column_and_reported(tmp_path):
    """Constant beyond the last column: the ring core biased to 1.2 .. 1.4 T with data whose last column is 0.5 T sees
    the values of that column (the linear core of mu_r 40 on the same mesh, to round-off), and
    fullwave.small_signal counts every quadrature point of the core beyond the column."""
    cols = [0.0, 1.0e-4, 0.5]
    tab = lambda v: C.ref.table(C.F_ROWS, cols, [[v[0], v[1], v[2]] for _ in C.F_ROWS])  # noqa: E731
    ss = {"model": "reversible", "mu_r_parallel": tab([100.0, 20.0, 40.0]),
          "mu_r_transverse": tab([100.0, 900.0, 900.0])}
    NI = C.ring_core_NI(300.0)
    r = axmp.Design(C.ring_core(C.object_law(ss), NI)).solve(tmp_path / "obj", verbose=0)
    lin = axmp.Design(C.ring_core(C.linear(40.0), NI)).solve(tmp_path / "lin", verbose=0)
    assert C.max_rel(C.Zs(r), C.Zs(lin)) < TOL_SAME_OPERATOR, (C.Zs(r), C.Zs(lin))
    rep = r.data["fullwave"]["small_signal"]["fe"]
    assert rep["B_last_column_T"] == 0.5 and rep["max_bias_T"] > 1.2, rep
    assert rep["points_beyond_last_column"] == rep["points"] > 0 and rep["static_field"] == ["toroidal"], rep


@needs_3d
def test_3d_legacy_warning_does_not_depend_on_the_partition(tmp_path):
    """The legacy-iron warning of the 3D full wave is decided over all ranks: a TEM line whose PML layer alone is
    legacy iron (mu_r 1: the line itself is unchanged), on three ranks: rank 0, which writes the results, holds no
    iron there (decided from rank 0's elements, the warning was missing with 3, 4, 6 and 8 ranks and present with 2)."""
    doc = _tem(tmp_path, "pml", dict(C.KNEE, mu_r=1.0), region="pml")
    data = axmp.Design(doc).solve(tmp_path / "run", verbose=0, mpi_ranks=3).data
    assert "3D full wave: iron uses its linear permeability mu_r (no static bias)" in data["warnings"], data["warnings"]


def test_iron_in_both_static_fields_reports_the_toroidal_bias_ignored(tmp_path):
    """The ring core with a toroidal winding and an axial background: the iron carries both static fields, the static
    solve follows the poloidal one (with its warning), and so does the full-wave tensor; the report marks it
    (toroidal_bias_ignored) and the sweep repeats the warning. The same core with the winding alone does not."""
    both = axmp.Design(C.ring_core(C.obj(40.0, 900.0), C.ring_core_NI(300.0), B0=0.2, freqs=[1.0e5]))
    one = axmp.Design(C.ring_core(C.obj(40.0, 900.0), C.ring_core_NI(300.0), freqs=[1.0e5]))
    rb, ro = both.solve(tmp_path / "both", verbose=0), one.solve(tmp_path / "one", verbose=0)
    sb, so = rb.data["fullwave"]["small_signal"]["fe"], ro.data["fullwave"]["small_signal"]["fe"]
    assert sb.get("toroidal_bias_ignored") is True and sb["static_field"] == ["poloidal"], sb
    assert any("toroidal bias is ignored" in w for w in rb.data["warnings"]), rb.data["warnings"]
    assert "toroidal_bias_ignored" not in so and so["static_field"] == ["toroidal"], so
