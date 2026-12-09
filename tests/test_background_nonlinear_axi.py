"""A background field with a nonlinear magnetic law in the axisymmetric static engine (docs/design_format.md,
"Background field" and "Nonlinear iron in a background field").

The engine keeps the reduced (scattered) field u and evaluates the law at the total field B_tot = B_bg + curl u, in
magnetization form: F = H(B_bg + curl u) - nu_vac B_bg in magnetic elements, nu_vac curl u in vacuum. Every consumer
of the static field's permeability (the pickup problems, the surface losses, the full-wave sweeps) reads it at
B_tot. The stored energy is not defined for such a design (D1): `energy_J`, `W_mag_J`, `g_factor` and the
benchmarks' `W_mag_at_req_J` and `cost` are present and null, with the coded finding `static.energy_undefined`, and
the reaction's secant quadratic form is reported as `reaction_secant_form_J`.

Cases: tests/data/background_nonlinear_axi/*.json (written before the first run); designs and measurements:
tests/_axi_background_cases.py. References, independent of the engine: the closed forms of
benchmarks/nonlinear_magnetic_reference.py, the record of the scalar-potential solver
benchmarks/nonlinear_shell_solver.py, the vacuum field of a winding (loop fields), the linear-material path of the
same engine, and the same iron driven by a winding.

Tolerances are ten times the value measured on lr7 (Xeon Gold 6330, MPI build) against an implementation of the
formulation, under the ceiling stated with each; the measured values are stated next to each tolerance below.
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess

import numpy as np
import pytest

import axionmultiphysics as axmp
from axionmultiphysics._paths import axmp_path

import _axi_background_cases as C

MU0 = C.MU0
SLOW = pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="slow (set AXMP_SLOW=1)")

ENERGY_UNDEFINED = "static.energy_undefined"
GRID_EDGE = "background.grid_edge_in_magnetic_region"
BILINEAR = "background.bilinear_grid"
NOT_CURL_FREE = "background.not_curl_free"
CANCELLATION = "background.cancellation"
OLD_W_MAG_WARNING = "a background field is present: W_mag and cost exclude the background magnet"
OUTSIDE_WARNING = ("parts of superconductors, cavities or windings lie outside the background field grid "
                   "(taken as zero there)")


def solve(doc, tmp_path, name):
    return axmp.Design(doc).solve(workdir=str(tmp_path / name), verbose=0)


def poloidal(res) -> dict:
    return res.data["static"]["poloidal"]


def finding_codes(res) -> list[str]:
    return [f.get("code") for f in res.data.get("findings", [])]


def force_codes(res) -> list[str]:
    """The findings of the force post-processing (forces.*: a body that keeps the surface form, a cluster of touching
    bodies, a squeezed layer), which do not depend on the background."""
    return [c for c in finding_codes(res) if c.startswith("forces.")]


def background_codes(res) -> list[str]:
    return [c for c in finding_codes(res) if not c.startswith("forces.")]


def the_finding(res, code: str, where: str | None = None) -> dict:
    found = [f for f in res.data.get("findings", []) if f.get("code") == code and where in (None, f.get("where"))]
    assert len(found) == 1, (code, where, res.data.get("findings"))
    return found[0]


def assert_coded_warning(res, code: str):
    """A design that uses the new capability carries each finding in `warnings` too, as "<code>: <message>"."""
    assert any(w.startswith(code + ": ") for w in res.data["warnings"]), (code, res.data["warnings"])


def assert_energy_undefined(res):
    """D1: the energy and everything computed from it are present and null; the reason is a coded finding."""
    po = poloidal(res)
    assert "energy_J" in po and po["energy_J"] is None, po.get("energy_J")
    c = res.data["coupling"]
    assert "W_mag_J" in c and c["W_mag_J"] is None, c.get("W_mag_J")
    assert "g_factor" in c and c["g_factor"] is None, c.get("g_factor")
    f = the_finding(res, ENERGY_UNDEFINED, "/background")
    assert f["kind"] == "warning", f
    assert_coded_warning(res, ENERGY_UNDEFINED)
    assert OLD_W_MAG_WARNING not in res.data["warnings"]


def interior_error(res, B_in: float) -> np.ndarray:
    p = C.case("sphere_uniform")["sample_points"]
    Br, Bz = C.sample(res, p["rho_m"], p["z_m"])
    return np.hypot(Br, Bz - B_in) / abs(B_in)


# ---------------------------------------------------------------------------------------------- the solid sphere
# Measured at h = 0.01 m (sphere radius 0.1 m, order 2): the largest interior error of B relative to the closed form,
# and the relative error of reaction_secant_form_J against its closed form. Tolerance: 10x, ceiling 1e-3.
SPHERE_MEASURED = {  # (material, B0): (B error, secant-form error)
    ("knee", 0.3): (2.79e-5, 3.64e-5), ("knee", 0.668): (2.80e-5, 3.78e-5), ("knee", 1.0): (1.00e-5, 5.46e-6),
    ("knee", 3.0): (4.75e-6, 8.63e-6), ("table", 0.1): (2.79e-5, 3.64e-5), ("table", 0.4): (2.95e-5, 3.63e-5),
    ("table", 0.6): (1.88e-5, 1.03e-5), ("table", 3.0): (4.15e-6, 9.07e-6)}


def test_saturated_sphere_in_a_uniform_background(tmp_path):
    """The fast representative: a knee-law sphere (mu_r 1000, B_sat 2 T) in 1 T, interior 2.332 T (closed form);
    a background-only drive converges by the residual test; D1."""
    ref = C.sphere_reference("knee", 1.0)
    assert ref["B_in_T"] == pytest.approx(2.332, abs=1e-6)  # the review number
    res = solve(C.sphere_design("knee", 1.0, 0.01), tmp_path, "sphere")
    assert interior_error(res, ref["B_in_T"]).max() < 10 * SPHERE_MEASURED[("knee", 1.0)][0]
    sv = poloidal(res)["solver"]
    assert sv["nonlinear"] is True and sv["converged"] is True, sv
    # relative to the residual at u = 0, which is the background's drive alone (measured 1.4e-14 in 4 iterations)
    assert sv["relative_residual"] < 1e-8, sv["relative_residual"]
    assert sv["newton_iterations"] <= 10, sv["newton_iterations"]
    po = poloidal(res)
    assert po["reaction_secant_form_J"] == pytest.approx(ref["reaction_secant_form_J"],
                                                         rel=10 * SPHERE_MEASURED[("knee", 1.0)][1])
    # today's quadratic form of the reduced field is the same number
    assert po["energy_quadratic_J"] == po["reaction_secant_form_J"]
    assert_energy_undefined(res)
    # a uniform background raises none of the background indicators
    assert sorted(finding_codes(res)) == [ENERGY_UNDEFINED], finding_codes(res)


@pytest.mark.parametrize("material, B0", [k for k in SPHERE_MEASURED if k != ("knee", 1.0)])
def test_sphere_below_at_and_above_the_knee(tmp_path, material, B0):
    """Knee law: below the knee (0.3 T), exactly at it (B0 = 0.668 T puts the interior at B_sat), above and far
    above; table law: inside its first segment, mid-table, near its last point and on the continuation."""
    ref = C.sphere_reference(material, B0)
    res = solve(C.sphere_design(material, B0, 0.01), tmp_path, f"{material}_{B0}")
    err_B, err_W = SPHERE_MEASURED[(material, B0)]
    assert interior_error(res, ref["B_in_T"]).max() < 10 * err_B
    assert poloidal(res)["reaction_secant_form_J"] == pytest.approx(ref["reaction_secant_form_J"], rel=10 * err_W)
    sv = poloidal(res)["solver"]
    assert sv["converged"] is True and sv["relative_residual"] < 1e-8, sv


@SLOW
@pytest.mark.parametrize("material, B0, measured", [("knee", 1.0, (1.00e-7, 4.0)), ("table", 0.6, (2.64e-7, 4.23)),
                                                    ("knee", 0.3, (2.08e-7, 4.0))])
def test_sphere_mesh_convergence(tmp_path, material, B0, measured):
    """Two uniform refinements of the h = 0.02 m mesh: the mean interior error falls at the order of the linear
    problem on the same meshes (4.0 measured below the knee; the interior field is a polynomial of the space, so it
    converges at 2p = 4 for order 2). Measured orders 4.0 (knee, 1 T) and 4.23 (table, 0.6 T); bound 3.5."""
    ref = C.sphere_reference(material, B0)
    errs = []
    for k in (0, 1, 2):
        d = C.sphere_design(material, B0, 0.02)
        d["mesh"]["refinements"] = k
        errs.append(interior_error(solve(d, tmp_path, f"r{k}"), ref["B_in_T"]).mean())
    order = math.log2(errs[1] / errs[2])
    assert order > 3.5, (errs, order)
    assert errs[2] < 10 * measured[0], errs


# ---------------------------------------------------------------------------------------------- the shell
# Measured at h = 0.02 m and 0.01 m (relative to the solver record); tolerance 10x the larger, ceiling 1e-3.
SHELL_TOL = {"gamma1": 1.2e-4, "gamma2": 1.0e-4, "dipole": 5.0e-5}


def shell_errors(res, which: str) -> dict:
    c = C.case("shell_gradient")
    v, ref = c["variants"]["cases"][which], c["reference"][which]
    bg = C.nmr.Background.gradient(v["B0_T"], v["dBz_dz_T_per_m"])
    g = C.cavity_gamma(res)
    m = C.dipole_moment(res, bg)
    return {"gamma1": g[0] / ref["gamma1_T"]["value"] - 1, "gamma2": g[1] / ref["gamma2_T_per_m"]["value"] - 1,
            "dipole": m / ref["dipole_A_m2"]["value"] - 1}


@pytest.mark.parametrize("which", ["table", "knee"])
def test_saturating_shell_in_a_gradient_background(tmp_path, which):
    """A thick shell (a = 0.8 m, b = 1 m) partly saturated by a harmonic gradient background (the table law of
    `c1_table_law` in 0.2 T + 0.4 T/m, 35 % of the iron above 1.7 T; the knee law in 0.3 T + 0.6 T/m, 45 % above
    2 T) against the independent scalar-potential solver: the cavity's centre field and gradient and the reaction's
    dipole. Measured 1.1e-5, 6.0e-7, 8.1e-7 (table) and 7.5e-6, 9.2e-6, 2.0e-6 (knee) at h = 0.02 m. A background
    evaluated at the element centre instead of the quadrature points errs by 9e-4 to 2.3e-3 here."""
    res = solve(C.shell_design(which, 0.02), tmp_path, which)
    e = shell_errors(res, which)
    for q, tol in SHELL_TOL.items():
        assert abs(e[q]) < tol, (q, e)
    sv = poloidal(res)["solver"]
    assert sv["converged"] is True and sv["relative_residual"] < 1e-8, sv
    # an exactly tabulated quadrupole is curl-free and its potential lies in the order-2 space: no indicator fires
    assert sorted(finding_codes(res)) == [ENERGY_UNDEFINED], finding_codes(res)


@SLOW
@pytest.mark.parametrize("which", ["table", "knee"])
def test_shell_mesh_convergence(tmp_path, which):
    """The errors against the reference fall from h = 0.04 m to h = 0.02 m by more than 4 (measured 20 to 30 for
    the centre field, 70 to 1000 for the gradient; the finer level is limited by the reference and the fit, about
    5e-6)."""
    coarse = shell_errors(solve(C.shell_design(which, 0.04), tmp_path, "h4"), which)
    fine = shell_errors(solve(C.shell_design(which, 0.02), tmp_path, "h2"), which)
    for q in ("gamma1", "gamma2"):
        assert abs(fine[q]) < abs(coarse[q]) / 4, (q, coarse, fine)


# ---------------------------------------------------------------------------------------------- the linear limit
# The two paths solve the same discrete equations; measured differences 1e-15 to 7e-14 (both pickups); bound 1e-12
# (10x the largest, rounded up), ceiling the Newton tolerance 1e-10.
LINEAR_LIMIT_TOL = 1e-12


@pytest.mark.parametrize("pickup", ["coax", "ring"])
def test_linear_limit_equals_the_linear_material(tmp_path, pickup):
    """A knee law with B_sat = 1000 T (mu_r 50) in a non-uniform harmonic grid background equals the linear material
    mu_r = 50: fields, the iron's force, Psi, L_p, Gamma and the sweep."""
    c = C.case("linear_limit")
    lin = solve(C.linear_limit_design("lin", pickup), tmp_path, "lin")
    knee = solve(C.linear_limit_design("knee_hi", pickup), tmp_path, "knee")
    p = c["sample_points"]
    a, b = C.sample(knee, p["rho_m"], p["z_m"]), C.sample(lin, p["rho_m"], p["z_m"])
    scale = np.hypot(*b).max()
    assert np.hypot(a[0] - b[0], a[1] - b[1]).max() < LINEAR_LIMIT_TOL * scale
    for key in ("Psi_SI_H_T_m2", "L_p_H"):
        assert knee.coupling[key] == pytest.approx(lin.coupling[key], rel=LINEAR_LIMIT_TOL, abs=1e-300)
    ga, gb = knee.data["pickup"]["losses"]["surfaces"], lin.data["pickup"]["losses"]["surfaces"]
    assert set(ga) == set(gb) and ga
    for s in gb:
        assert ga[s]["Gamma"] == pytest.approx(gb[s]["Gamma"], rel=LINEAR_LIMIT_TOL)
    fa, fb = knee.data["forces"]["iron:core"]["Fz_N"], lin.data["forces"]["magnetic:core"]["Fz_N"]
    assert fa == pytest.approx(fb, rel=LINEAR_LIMIT_TOL)
    sa, sb = knee.data["fullwave"]["sweep"], lin.data["fullwave"]["sweep"]
    assert len(sa) == len(sb) == 2
    for x, y in zip(sa, sb):
        assert x["L_H"] == pytest.approx(y["L_H"], rel=LINEAR_LIMIT_TOL)
        assert x["Psi_abs"] == pytest.approx(y["Psi_abs"], rel=LINEAR_LIMIT_TOL, abs=1e-300)
    # the linear design keeps its energy; the iron one reports the secant form, equal to it in this limit
    assert poloidal(knee)["reaction_secant_form_J"] == pytest.approx(poloidal(lin)["energy_J"], rel=LINEAR_LIMIT_TOL)
    assert_energy_undefined(knee)
    assert sorted(background_codes(knee)) == [ENERGY_UNDEFINED], finding_codes(knee)
    assert "reaction_secant_form_J" not in poloidal(lin) and not background_codes(lin)
    # with the ring pickup bonded to the core, both report the cluster (forces.contact_split) and the core's surface
    # form (forces.surface_form, kind info); the coax pickup leaves the core isolated
    assert force_codes(knee) == force_codes(lin)


# ---------------------------------------------------------------------------------------------- equivalent windings
# Same meshes; spacing 0.01 m. Measured (coax, ring): B 5.7e-6 and 6.1e-6 of max |B|; Psi 8.8e-7 (coax); L_p 6.6e-8
# and 1.1e-9; Gamma 2e-8 and 6.6e-8 (ring); sweep L_H 2.8e-6 and 1.0e-9, Psi_abs 4.4e-6 (coax); the iron's force
# 4.2e-5 and 9.2e-5 of itself. Tolerances 10x; ceiling 1e-3 (the grid's O(h^3) interpolation error at h = 0.01 m).
EQUIVALENT_TOL = {"B": 6.2e-5, "Psi": 1e-5, "L_p": 1e-6, "Gamma": 1e-6, "sweep_L": 3e-5, "sweep_Psi": 5e-5,
                  "force": 1e-3}


@pytest.mark.parametrize("pickup", ["coax", "ring"])
def test_background_equals_the_equivalent_winding(tmp_path, pickup):
    """A ring of knee-law iron (mu_r 1000, B_sat 1.5 T; 91 % of it above B_sat, |B| from 0.93 to 2.02 T) driven by
    a solenoid winding (A) and by that winding's vacuum field as a grid background (B), with a coaxial port pickup
    (Psi, L_p, TM sweep) or a slit superconducting ring and a copper ring on the iron (L_p, Gamma, TE sweep). A
    permeability of the pickup, loss or RF problems evaluated at the reaction field instead of the total field
    changes L_p by 22 % (ring) to 8x (coax) and Gamma by 40 % in (B)."""
    c = C.case("equivalent_windings")
    da, db = C.equivalent_designs(0.01, pickup)
    ra, rb = solve(da, tmp_path, "winding"), solve(db, tmp_path, "background")
    assert ra.data["mesh"]["dofs"] == rb.data["mesh"]["dofs"]  # the same mesh
    p = c["sample_points"]
    a, b = C.sample(ra, p["rho_m"], p["z_m"]), C.sample(rb, p["rho_m"], p["z_m"])
    # the case saturates: the probe points inside the ring span the knee
    inside = np.hypot(*a)[:7]
    assert inside.min() < 1.5 < inside.max(), inside
    assert np.hypot(a[0] - b[0], a[1] - b[1]).max() < EQUIVALENT_TOL["B"] * np.hypot(*a).max()
    assert rb.coupling["L_p_H"] == pytest.approx(ra.coupling["L_p_H"], rel=EQUIVALENT_TOL["L_p"])
    if pickup == "coax":
        assert abs(ra.coupling["Psi_SI_H_T_m2"]) > 0
        assert rb.coupling["Psi_SI_H_T_m2"] == pytest.approx(ra.coupling["Psi_SI_H_T_m2"], rel=EQUIVALENT_TOL["Psi"])
    ga, gb = ra.data["pickup"]["losses"]["surfaces"], rb.data["pickup"]["losses"]["surfaces"]
    assert set(ga) == set(gb) and ga
    for s in ga:
        assert gb[s]["Gamma"] == pytest.approx(ga[s]["Gamma"], rel=EQUIVALENT_TOL["Gamma"])
    sa, sb = ra.data["fullwave"]["sweep"], rb.data["fullwave"]["sweep"]
    assert len(sa) == len(sb) == 2
    for x, y in zip(sa, sb):
        assert y["L_H"] == pytest.approx(x["L_H"], rel=EQUIVALENT_TOL["sweep_L"])
        if pickup == "coax":
            assert y["Psi_abs"] == pytest.approx(x["Psi_abs"], rel=EQUIVALENT_TOL["sweep_Psi"])
    # The surface integral of the Maxwell traction on the core: the same faces and the same field in both designs
    # (measured 4.2e-5 of itself, coax and ring). The reported force is the volume form where the core is isolated
    # (coax: 0.0683 N against -40.54 N for the surface integral); its layer depends on the obstacles around the core,
    # which differ between the designs (the winding region is one in A only), so it is compared relative to the surface
    # integral's size (measured 3.4e-4 N, 8.3e-6 of it); with the ring pickup the core touches the pickup and keeps the
    # surface form (measured 9.2e-5).
    fa, fb = ra.data["forces"]["iron:core"], rb.data["forces"]["iron:core"]
    sa, sb = fa.get("Fz_surface_N", fa["Fz_N"]), fb.get("Fz_surface_N", fb["Fz_N"])
    assert sb == pytest.approx(sa, rel=EQUIVALENT_TOL["force"])
    assert fa["method"] == fb["method"]
    assert abs(fb["Fz_N"] - fa["Fz_N"]) < EQUIVALENT_TOL["force"] * abs(sa)
    assert not background_codes(ra)   # no background: nothing new
    assert_energy_undefined(rb)
    # nothing is shielded here (the reaction is 3 % of the background in the winding's region): no indicator fires
    assert background_codes(rb) == [ENERGY_UNDEFINED], rb.data.get("findings")
    assert force_codes(ra) == force_codes(rb)  # the ring pickup bonded to the core: the same force findings


@SLOW
def test_equivalent_winding_difference_follows_the_grid(tmp_path):
    """The coax sweep's difference at 100 MHz, which the grid's interpolation sets, falls when the grid spacing is
    halved (from 0.02 m to 0.01 m; the bicubic interpolant converges at order 3)."""
    da, _ = C.equivalent_designs(0.01, "coax")
    ra = solve(da, tmp_path, "winding")
    diffs = []
    for sp in (0.02, 0.01):
        _, db = C.equivalent_designs(sp, "coax")
        rb = solve(db, tmp_path, f"bg_{sp}")
        x, y = ra.data["fullwave"]["sweep"][1], rb.data["fullwave"]["sweep"][1]
        diffs.append(abs(y["Psi_abs"] / x["Psi_abs"] - 1))
    assert diffs[1] < diffs[0] / 4, diffs  # measured 11-fold


# ---------------------------------------------------------------------------------------------- circuits
def test_persistent_circuit_with_a_background(tmp_path):
    """A persistent circuit (10 turns, zero linkage) around saturating iron in a uniform 0.5 T background: the Newton
    iteration converges, its first step has full length (the linkage constraints are linear, so a full first step
    makes every later iterate feasible; with the line search the first step is halved here, measured), and the
    linkage meets its target."""
    c = C.case("circuit_background")
    res = solve(copy.deepcopy(c["design"]), tmp_path, "circuit")
    sv = poloidal(res)["solver"]
    assert sv["converged"] is True and sv["relative_residual"] < 1e-8, sv
    assert sv["history"][0]["step"] == 1.0, [h["step"] for h in sv["history"]]
    chk = [x for x in res.data["checks"] if x["name"] == "circuit flux linkage: pc"]
    assert len(chk) == 1 and abs(chk[0]["relative"]) < 1e-6, chk
    circ = sv["circuits"][0]
    assert circ["background_linkage_Wb"] == pytest.approx(10 * 0.5 * math.pi * 0.125 ** 2, rel=0.05)
    assert not any(w.startswith("circuit 'pc'") for w in res.data["warnings"]), res.data["warnings"]
    # the case saturates (73 % of the core above B_sat, measured)
    rr, zz = np.meshgrid(np.linspace(0.0005, 0.0995, 20), np.linspace(-0.199, 0.199, 40))
    B = np.hypot(*C.sample(res, rr.ravel(), zz.ravel()))
    assert np.sum(rr.ravel() * (B > 1.5)) / np.sum(rr.ravel()) > 0.5
    assert_energy_undefined(res)


# ---------------------------------------------------------------------------------------------- refusals and findings
def test_grid_edge_inside_nonlinear_iron_is_refused(tmp_path):
    """D14: the grid's edge at r = 0.3 m cuts the iron ring (0.2 to 0.4 m): a full-strength current sheet inside the
    iron. Refused with a code, at /background, naming the region."""
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        solve(C.finding_design("grid_edge", "knee"), tmp_path, "edge")
    assert e.value.code == GRID_EDGE, (e.value.code, str(e.value))
    assert e.value.where == "/background"
    assert "'ring'" in str(e.value)


@pytest.mark.skipif(axmp_path() is None, reason="axmp executable not built")
def test_grid_edge_refusal_through_the_command_line(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps(C.finding_design("grid_edge", "knee")))
    out = subprocess.run([axmp_path(), "solve", str(p), "-o", str(tmp_path / "o"), "-v", "0"], capture_output=True,
                         text=True)
    assert out.returncode == 1, out
    status = json.loads((tmp_path / "o" / "axmp_status.json").read_text())
    assert status["ok"] is False and status["code"] == GRID_EDGE and status["where"] == "/background", status


def test_grid_edge_inside_a_linear_region_is_a_finding(tmp_path):
    """The same cut through a linear region (mu_r 100) keeps solving, as it did; it gains one finding, in `findings`
    only, that carries the sheet's size: nu_vac times the tangential background at the cut (B_z = 0.1 T at r = 0.3 m)."""
    res = solve(C.finding_design("grid_edge", "lin"), tmp_path, "edge_lin")
    f = the_finding(res, GRID_EDGE)
    assert f["kind"] == "warning" and f["where"] == "/background", f
    regions = f["details"]["regions"]
    assert [r["region"] for r in regions] == ["ring"]
    assert regions[0]["tangential_B_T"] == pytest.approx(0.1, rel=1e-9)
    assert regions[0]["sheet_current_A_per_m"] == pytest.approx(0.1 / MU0, rel=1e-9)
    # the cut makes the ring keep the surface form of its force: a finding of kind info, not in warnings
    assert finding_codes(res) == [GRID_EDGE, "forces.surface_form"]
    fs = the_finding(res, "forces.surface_form")
    assert fs["kind"] == "info" and fs["details"] == {"body": "ring", "touches": "the edge of the background grid"}, fs
    assert res.data["warnings"] == []   # as on main: nothing reaches `warnings` of an existing design


def test_bilinear_grid_with_nonlinear_iron_is_refused(tmp_path):
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        solve(C.finding_design("bilinear", "knee"), tmp_path, "bilinear")
    assert e.value.code == BILINEAR, (e.value.code, str(e.value))
    assert e.value.where == "/background/interpolation"


def test_bilinear_grid_with_a_linear_region_is_a_finding(tmp_path):
    res = solve(C.finding_design("bilinear", "lin"), tmp_path, "bilinear_lin")
    f = the_finding(res, BILINEAR)
    assert f["kind"] == "warning" and f["where"] == "/background/interpolation", f
    assert finding_codes(res) == [BILINEAR]
    assert res.data["warnings"] == []


def test_background_that_is_not_curl_free_is_reported(tmp_path):
    """B_z = 1 T + (2 T/m) r has the uniform curl -2 T/m: inside the iron it acts as the current density
    (2 T/m) / mu0 = 1.59e6 A/m^2. The indicator (the background's load tested with functions supported inside the
    region) reports it per region, as a current density, a sheet current and a field."""
    res = solve(C.finding_design("not_curl_free"), tmp_path, "sheared")
    f = the_finding(res, NOT_CURL_FREE)
    assert f["kind"] == "warning", f
    regions = f["details"]["regions"]
    assert [r["region"] for r in regions] == ["ball"]
    assert regions[0]["current_density_A_per_m2"] == pytest.approx(2.0 / MU0, rel=0.1)
    assert regions[0]["field_T"] > 0 and regions[0]["sheet_current_A_per_m"] > 0
    assert_coded_warning(res, NOT_CURL_FREE)


@pytest.mark.parametrize("variant, fires", [("gradient", True), ("uniform", False)])
def test_cancellation_indicator(tmp_path, variant, fires):
    """A closed high-permeability shell (mu_r 1e4, a/b = 0.9) shields its cavity by about 600, so the cavity's total
    field is a small difference of the background and the reaction. At order 1 the interpolant of A_bg = B0 r / 2
    is exact (no finding), that of the gradient's A_bg = beta_2 z r is not, and its error |B_bg - curl(I_h A_bg)|
    exceeds the cavity's own field (estimated 15-fold): `background.cancellation`, naming the cavity."""
    res = solve(C.finding_design("cancellation", variant), tmp_path, variant)
    if fires:
        f = the_finding(res, CANCELLATION)
        assert f["kind"] == "warning", f
        assert "cavity" in [r["region"] for r in f["details"]["regions"]], f
        assert_coded_warning(res, CANCELLATION)
    else:
        assert CANCELLATION not in finding_codes(res), res.data.get("findings")


def test_nonlinear_iron_outside_the_grid(tmp_path):
    """Iron wholly outside the grid sees no background (the grid's field is zero outside it): its field equals that
    of the same design without a background (measured: equal to the last bit). The existing warning about parts
    outside the grid is unchanged, word for word."""
    d = C.finding_design("outside")
    res = solve(copy.deepcopy(d), tmp_path, "bg")
    d0 = copy.deepcopy(d)
    d0.pop("background")
    r0 = solve(d0, tmp_path, "nobg")
    rr, zz = np.meshgrid(np.linspace(0.355, 0.445, 10), np.linspace(-0.045, 0.045, 10))
    a, b = C.sample(res, rr.ravel(), zz.ravel()), C.sample(r0, rr.ravel(), zz.ravel())
    assert np.hypot(a[0] - b[0], a[1] - b[1]).max() <= 1e-12 * np.hypot(*b).max()
    assert OUTSIDE_WARNING in res.data["warnings"]
    assert GRID_EDGE not in finding_codes(res)
    assert_energy_undefined(res)
    # the iron sees no background, which a finding says (mirrored to warnings: a law is present)
    f = the_finding(res, "background.magnetic_region_outside_grid")
    assert f["details"]["regions"] == ["ring"], f
    assert_coded_warning(res, "background.magnetic_region_outside_grid")


# ---------------------------------------------------------------------------------------------- consumers of the energy
def test_adapt_default_watch_drops_W_mag(tmp_path):
    """Adaptive refinement with the default watch list runs without W_mag and says so (a finding at
    /mesh/adapt/watch); its history rows carry W_mag_J as null. The reaction's secant form takes W_mag's place in the
    list (without it a design without a pickup watches only zeros)."""
    d = C.sphere_design("knee", 1.0, 0.02)
    d["mesh"]["adapt"] = {"cycles": 2}
    res = solve(d, tmp_path, "adapt")
    ad = res.data["adapt"]
    assert ad["watch"] == ["Psi", "L_p", "reaction_secant_form"], ad["watch"]
    assert ad["history"] and all("W_mag_J" in row and row["W_mag_J"] is None for row in ad["history"])
    assert the_finding(res, ENERGY_UNDEFINED, "/mesh/adapt/watch")["kind"] == "warning"
    assert_energy_undefined(res)


def test_adapt_explicit_W_mag_is_refused(tmp_path):
    d = C.sphere_design("knee", 1.0, 0.02)
    d["mesh"]["adapt"] = {"cycles": 2, "watch": ["Psi", "W_mag"]}
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        solve(d, tmp_path, "adapt")
    assert e.value.code == ENERGY_UNDEFINED and e.value.where == "/mesh/adapt/watch", (e.value.code, str(e.value))


def _parametric_sphere() -> dict:
    d = C.sphere_design("knee", 1.0, 0.02)
    d["parameters"] = {"R": 0.1}
    half = math.pi / 2
    d["regions"][0]["shape"] = {"contour": {"start": [0.0, "-R"], "segments": [
        {"ellipse": {"center": [0.0, 0.0], "axes": ["R", "R"], "t": [-half, half]}}, {"line": [0.0, "-R"]}]}}
    return d


@pytest.mark.parametrize("objective", ["W_mag", "g_factor"])
def test_sensitivity_of_the_energy_is_refused(tmp_path, objective):
    res = solve(_parametric_sphere(), tmp_path, "sens")
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        res.sensitivities(params=["R"], objectives=[objective], method="fd_remesh")
    assert e.value.code == ENERGY_UNDEFINED, (e.value.code, str(e.value))


def test_benchmark_block_with_an_undefined_energy(tmp_path):
    """A pickup with a benchmark: the amplitude to the requirement is reported, the energy and the cost at it are not
    (present and null, with a note); the summary says "not defined"; the cost objectives refuse."""
    from axionmultiphysics import global_opt

    _, db = C.equivalent_designs(0.02, "coax")
    db.pop("fullwave")
    db["benchmarks"] = ["optimistic"]
    res = solve(db, tmp_path, "bench")
    b = res.data["benchmarks"][0]
    assert b["amplitude_scale"] > 0 and b["F_over_F_req"] > 0
    for key in ("W_mag_at_req_J", "cost"):
        assert key in b and b[key] is None, (key, b.get(key))
    assert "not defined" in b["cost_note"]
    assert "cost_optimal_size" not in b
    # the amplitude note names both reasons why scaling is approximate (nonlinear iron and the background field)
    assert "nonlinear" in b["note"] and "background" in b["note"], b["note"]
    text = res.summary()
    assert "W_mag    = not defined" in text and "cost = not defined" in text, text
    assert res.W is None and res.g is None
    assert global_opt.quantity(res, "amplitude_scale") == pytest.approx(b["amplitude_scale"])
    for q in ("W_mag", "cost", "W_at_req", "g_factor"):
        with pytest.raises(ValueError) as e:
            global_opt.quantity(res, q)
        assert getattr(e.value, "code", None) == ENERGY_UNDEFINED, (q, e.value)
