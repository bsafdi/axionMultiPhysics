"""Magnetic loads on magnetic bodies in the mechanics (docs/design_format.md, "Mechanics and thermal"; design note
section 6.2, "Magnetic loads for the mechanics").

The total stress t is divergence-free and its traction is continuous with the vacuum Maxwell stress; inside a magnetic
body the field carries the part tau = sym(H B^T) - pi I of it, and the elastic law acts on t - tau. The default is
the dipole (Kelvin) form, pi = mu0 |H|^2 / 2; `mechanics.magnetic_stress_form: "minkowski"` selects pi = H . B - w.
The mechanics receives (1) the surface traction of the vacuum Maxwell stress, [(B . n) B - |B|^2 n / 2] / mu0 with B
on the non-magnetic side, on every face of a magnetic solid region whose other side is not magnetic, and the
virtual-gap traction of the force computation on contact faces; (2) the volume load -int tau : e(v) dV over every
magnetic solid region. (2) has no resultant and no moment, so net forces, torques and reactions are those of (1),
equal to the body's force in `forces`. A surface traction alone is not offered (wrong as M -> 0: it would strain a
weakly magnetic body by the free-space Maxwell stress). A structural region that is magnetic and carries current is
refused. The reported stress is the total t; `tau_*` (sample_mech) give tau. Lists:
`mechanics.magnetic_traction_bodies`. This changes the mechanics results of existing designs with a structural
magnetic body (a declared change; the G0 entry design_mechanics_iron_axi is re-recorded).

References: Hill's mean-strain theorem with the interior stress (v linear in the weak form: int C : e(u) dV =
int sym(t_vac (x) x) dA - int tau dV, so the mean strain is S : (sigma_bar_surface - tau_bar) and the volume mean of
the total stress is sigma_bar_surface), with the uniformly magnetized sphere's traction and tau in closed form
(benchmarks/force_energy_reference.sphere_mean_strain_with_interior_stress); for a free homogeneous body a uniform tau
acts as the eigenstrain -S : tau (displacement difference -(S : tau) x); the exact discrete equilibrium of the
mechanics against the magnetic force resultant. A test-only switch, the environment variable
AXMP_TEST_MECH_NO_MAGNETIC_INTERIOR_STRESS=1, drops (2) for the tests that compare with and without it.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import _forces_energy_cases as C
import axionmultiphysics as axmp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
A = 0.1
V = 4 * math.pi * A ** 3 / 3

_SOLVED: dict = {}
NO_TAU = "AXMP_TEST_MECH_NO_MAGNETIC_INTERIOR_STRESS"


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("magnetic_loads_mechanics")

    def run(cid: str, without_tau: bool = False):
        key = (cid, without_tau)
        if key not in _SOLVED:
            old = os.environ.pop(NO_TAU, None)
            try:
                if without_tau:
                    os.environ[NO_TAU] = "1"
                _SOLVED[key] = C.solve(axmp, cid, root, tag="_no_tau" if without_tau else "")
            finally:
                os.environ.pop(NO_TAU, None)
                if old is not None:
                    os.environ[NO_TAU] = old
        return _SOLVED[key]

    return run


# Tolerances, ceilings. The traction is the vacuum-side field of the 2D surface form (main: 0.06-0.25 % in the force
# on h = 5 mm, order 2); the elasticity is order 2 on the same mesh, and the discrete mean-strain identity is exact up
# to quadrature. The mean strain is compared relative to |S : sigma_bar_surface| + |S : tau| (the strain is their
# difference: 0.7, 0.4 and 0.05 of that sum at 0.3, 1 and 3 T).
# Measured with the implementation (lr8): ten times the value under the ceiling (in brackets), the ceiling where ten
# times exceeds it, the floor 1e-12 for a round-off identity.
TOL_MEAN_STRAIN = 1e-2    # measured 2.3e-3 (0.3 T), 1.1e-3 (1 T), 2.8e-4 (3 T), minkowski 1.2e-3, bonded 1.0e-3 [1e-2]
TOL_MEAN_STRESS = 1e-2    # the volume mean of the sampled total stress (quadrature of sampled values): 9.4e-4 [3e-2]
TOL_TAU = 3e-4            # tau sampled inside the sphere against its uniform closed form: 2.9e-5 [1e-2]
TOL_RESULTANT = 1e-12     # the mechanics' applied load against `forces` (the same traction and faces; quadrature
#                           only): 4.3e-16 (armature), 3e-15 (3D sphere) [1e-6]
TOL_SAME = 1e-8           # reactions and resultants with and without the interior term (it sums to zero, so they
#                           differ by round-off): 1.1e-9 of the free sphere's near-zero net load, carried by the
#                           absolute term (1e-12 of the assembly scale); the armature's applied load 1.08e-9 with two
#                           OpenMP threads (the sum's order) [1e-8]
TOL_TAU_TOROIDAL = 1e-8   # tau in a ring core of a toroidal field against the law's closed form (H = NI / (2 pi r) is
#                           exact there): measured 1.4e-11 (tau_hoop), 5.4e-10 (tau_rr) [1e-6]
TOL_EIGENSTRAIN = 1.4e-4  # the displacement difference against -(S : tau) x, relative to (S : tau)_zz a: 1.4e-5 [2e-2]


def mean_strain_from_surface(res, a: float = A, n: int = 48) -> dict:
    """eps_bar_zz = (1/V) int u_z n_z dA, eps_bar_xx = (1/(2V)) int u_rho n_rho dA over the sphere r = a (sampled just
    inside the structure), Gauss-Legendre in theta."""
    x, w = np.polynomial.legendre.leggauss(n)
    th = 0.5 * math.pi * (x + 1)
    wt = 0.5 * math.pi * w
    rr = a * (1 - 1e-7)
    s = res.sample_mech(list(rr * np.sin(th)), list(rr * np.cos(th)))
    assert all(s["in_structure"]), s["in_structure"]
    ur, uz = np.asarray(s["u_r"]), np.asarray(s["u_z"])
    dA = 2 * math.pi * a * a * np.sin(th)
    vol = 4 * math.pi * a ** 3 / 3
    return {"zz": float(np.sum(wt * uz * np.cos(th) * dA)) / vol,
            "xx": float(np.sum(wt * ur * np.sin(th) * dA)) / (2 * vol)}


def hill(B0: float, E: float, nu: float, form: str = "dipole") -> dict:
    return C.fer.sphere_mean_strain_with_interior_stress(C.nmr.KneeLaw(1000.0, 2.0), B0, E, nu, form)


def assert_mean_strain(got: dict, ref: dict):
    scale = abs(ref["mean_strain_surface_only"]["zz"]) + abs(ref["S_tau"]["zz"])
    assert abs(got["zz"] - ref["mean_strain"]["zz"]) < TOL_MEAN_STRAIN * scale
    assert abs(got["xx"] - ref["mean_strain"]["xx"]) < TOL_MEAN_STRAIN * scale


def interior_points(a: float = A, n: int = 12):
    rng = np.random.default_rng(7)
    rr = 0.5 * a * np.sqrt(rng.random(n))
    th = math.pi * rng.random(n)
    return rr * np.sin(th) + 1e-6, rr * np.cos(th)


@pytest.mark.parametrize("B0", [0.3, 1.0, 3.0])
def test_free_sphere_mean_strain(solve, B0):
    """A free knee-law sphere in a uniform field (below the knee, saturated, deep in saturation): its mean strain
    against Hill's theorem with the closed-form traction and the dipole-form tau (the interior term changes the
    surface traction's strain by 0.4 % at 0.3 T, 44 % at 1 T and 90 % at 3 T: there the traction alone would give
    10 times the strain);
    the sphere is listed as magnetically loaded; no net axial load."""
    cid = f"axi_mech_ball_{B0:g}"
    p = C.params(cid)
    res = solve(cid)
    mech = res.data["mechanics"]
    assert mech["magnetic_traction_bodies"] == ["ball"]
    got = mean_strain_from_surface(res)
    ref = hill(B0, p["E"], p["nu"])
    print(B0, "mean strain", got, "closed form", ref["mean_strain"], "surface traction alone",
          ref["mean_strain_surface_only"])
    assert_mean_strain(got, ref)
    chk = mech["checks"]
    assert abs(chk["applied_Fz_N"]) < 1e-2 * chk["axial_load_scale_N"]


def test_minkowski_form_mean_strain(solve):
    """`magnetic_stress_form: "minkowski"` (pi = H . B - w): the mean strain of the sphere at 1 T with that tau
    (4.96e-6 along the field against 3.84e-6 for the dipole form: they differ by the pressure mu0 int M . dH)."""
    cid = "axi_mech_ball_minkowski_1"
    p = C.params(cid)
    got = mean_strain_from_surface(solve(cid))
    ref = hill(1.0, p["E"], p["nu"], "minkowski")
    print("minkowski: mean strain", got, "closed form", ref["mean_strain"])
    assert_mean_strain(got, ref)


@pytest.mark.parametrize("B0", [1.0, 3.0])
def test_reported_stress_is_the_total_stress(solve, B0):
    """The reported stress is t = C : e(u) + tau: its volume mean is the mean stress of the surface traction,
    whatever the form of tau (the elastic stress alone would miss tau: 38 % of sigma_bar_zz at 1 T); tau itself
    (sample_mech `tau_*`) is the sphere's uniform closed form inside."""
    cid = f"axi_mech_ball_{B0:g}"
    p = C.params(cid)
    res = solve(cid)
    ref = hill(B0, p["E"], p["nu"])
    xr, wr = np.polynomial.legendre.leggauss(12)
    xc, wc = np.polynomial.legendre.leggauss(24)
    r = 0.5 * A * (1 - 1e-6) * (xr + 1)
    wr = 0.5 * A * (1 - 1e-6) * wr
    R, Cth = np.meshgrid(r, xc, indexing="ij")
    W = np.outer(wr * r * r, wc) * 2 * math.pi
    s = res.sample_mech(list((R * np.sqrt(1 - Cth ** 2)).ravel()), list((R * Cth).ravel()))
    szz = float(np.sum(W.ravel() * np.asarray(s["sigma_zz"]))) / V
    sxx = float(np.sum(W.ravel() * 0.5 * (np.asarray(s["sigma_rr"]) + np.asarray(s["sigma_hoop"])))) / V
    tot = ref["mean_total_stress_Pa"]
    print(B0, "mean reported stress", szz, sxx, "closed form", tot)
    assert abs(szz - tot["zz"]) < TOL_MEAN_STRESS * abs(tot["zz"])
    assert abs(sxx - tot["xx"]) < TOL_MEAN_STRESS * abs(tot["zz"])
    rr, zz = interior_points()
    t = res.sample_mech(list(rr), list(zz))
    tau = ref["tau_Pa"]
    for k, v in (("tau_zz", tau["zz"]), ("tau_rr", tau["xx"]), ("tau_hoop", tau["xx"]), ("tau_rz", 0.0)):
        assert np.max(np.abs(np.asarray(t[k]) - v)) < TOL_TAU * abs(tau["zz"]), (k, t[k], v)


def test_interior_term_changes_the_strain_not_the_resultants(solve):
    """Between the default and the test-only switch without the interior term: the free sphere's displacement
    differs by -(S : tau) x (a uniform tau in a free homogeneous body acts as the eigenstrain -S : tau; at 1 T
    (S : tau)_zz = 3.0e-6 and (S : tau)_xx = -1.0e-6); applied resultants and reactions are identical, here and for
    the armature on its hanger (the interior term sums to zero on rigid motions)."""
    cid = "axi_mech_ball_1"
    p = C.params(cid)
    a, b = solve(cid), solve(cid, without_tau=True)
    st = hill(1.0, p["E"], p["nu"])["S_tau"]
    rr, zz = interior_points()
    sa, sb = a.sample_mech(list(rr), list(zz)), b.sample_mech(list(rr), list(zz))
    dur = np.asarray(sa["u_r"]) - np.asarray(sb["u_r"])
    duz = np.asarray(sa["u_z"]) - np.asarray(sb["u_z"])
    print("du_r / r", dur / rr, "du_z / z", duz / zz, "expected", -st["xx"], -st["zz"])
    assert np.max(np.abs(dur + st["xx"] * rr)) < TOL_EIGENSTRAIN * abs(st["zz"]) * A
    assert np.max(np.abs(duz + st["zz"] * zz)) < TOL_EIGENSTRAIN * abs(st["zz"]) * A
    for r1, r2 in ((a, b), (solve("axi_mech_lid"), solve("axi_mech_lid", without_tau=True))):
        c1, c2 = r1.data["mechanics"]["checks"], r2.data["mechanics"]["checks"]
        assert c1["applied_Fz_N"] == pytest.approx(c2["applied_Fz_N"], rel=TOL_SAME, abs=1e-12 * c1["assembly_scale_N"])
        for s1, s2 in zip(r1.data["mechanics"]["supports"], r2.data["mechanics"]["supports"]):
            assert s1["reaction_Fz_N"] == pytest.approx(s2["reaction_Fz_N"], rel=TOL_SAME,
                                                        abs=1e-12 * c1["assembly_scale_N"])


def test_weakly_magnetic_sphere_is_nearly_unstrained(solve):
    """A sphere of relative permeability 1.001 in 1 T: the mechanical stress is of order mu0 M^2 / 2 (10^-6 of the
    free-space Maxwell stress), so the strain stays below 1e-4 B^2 / (2 mu0 E) = 2.0e-10 (closed form 9.6e-13;
    a surface traction alone would give 3.1e-6, the free-space stress over E)."""
    cid = "axi_mech_weak_ball"
    p = C.params(cid)
    res = solve(cid)
    bound = 1e-4 * p["B0"] ** 2 / (2 * C.MU0 * p["E"])
    got = mean_strain_from_surface(res)
    umax = res.data["mechanics"]["regions"]["ball"]["u_max_m"]
    print("weak sphere: mean strain", got, "u_max / a", umax / A, "bound", bound)
    assert res.data["mechanics"]["magnetic_traction_bodies"] == ["ball"]
    assert abs(got["zz"]) < bound and abs(got["xx"]) < bound
    assert umax / A < bound


def test_magnetic_region_carrying_current_is_refused(tmp_path):
    """A structural region that is magnetic and carries current is refused before solving (div tau already contains
    mu0 J x H, so the Lorentz load and the interior stress would count it twice), with a code and the region. The
    case is a linear (mu_r 10) winding region: main solves it (only an iron winding region is refused today, by the
    parser, without a code)."""
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(C.design("axi_mech_magnetic_winding")).solve(str(tmp_path / "refused"), verbose=0)
    print(e.value.code, str(e.value))
    assert e.value.code == "mechanics.magnetic_current_region", (e.value.code, str(e.value))
    assert "'coil'" in str(e.value)


@pytest.mark.parametrize("B0", [1.0, 3.0])
def test_bonded_halves_mean_strain(solve, B0):
    """The same sphere as two bonded half balls: the virtual-gap tractions on the shared face are equal and opposite
    on the same nodes, and tau loads both halves, so the structure deforms as the whole sphere (both halves listed).
    With tau in one half only the mean strain would move by half of S : tau (1.5e-6 at 1 T)."""
    cid = f"axi_mech_split_{B0:g}"
    p = C.params(cid)
    res = solve(cid)
    assert sorted(res.data["mechanics"]["magnetic_traction_bodies"]) == ["lower", "upper"]
    got = mean_strain_from_surface(res)
    ref = hill(B0, p["E"], p["nu"])
    print(B0, "bonded halves: mean strain", got, "closed form", ref["mean_strain"])
    assert_mean_strain(got, ref)
    # the bonded pair is a cluster whose net load is corrected to its total; the surface loads applied to it are the
    # bodies' forces (vacuum faces and both sides of the contact), so the contact's two sides cancel in their sum
    # (the mean strain alone would not see a missing side: its traction acts at z = 0)
    (c,) = res.data["forces"]["clusters"]
    (net,) = res.data["mechanics"]["checks"]["magnetic_net_load"]
    print("cluster", c, "net load", net)
    assert sorted(net["bodies"]) == sorted(c["bodies"]) == ["iron:lower", "iron:upper"]
    assert net["applied_surface_Fz_N"] == pytest.approx(c["bodies_Fz_sum_N"], rel=1e-9,
                                                        abs=1e-9 * net["axial_load_scale_N"])


def test_armature_hanger_reaction_balances_the_magnetic_force(solve):
    """An armature in contact with a pot core whose iron is not structural, hung from a supported non-magnetic
    hanger: the armature's applied magnetic load is its force in `forces` (vacuum faces plus the virtual-gap
    traction on the contact faces), and the hanger's support reaction balances it."""
    res = solve("axi_mech_lid")
    mech = res.data["mechanics"]
    F = C.magnetic_force_2d(res, "lid")["Fz_N"]
    print("armature force", F, "mechanics", mech["checks"]["applied_Fz_N"], mech["supports"])
    assert mech["magnetic_traction_bodies"] == ["lid"]
    assert F < 0
    assert mech["checks"]["applied_Fz_N"] == pytest.approx(F, rel=TOL_RESULTANT)
    sup = {s["region"]: s for s in mech["supports"]}["hanger"]
    assert sup["reaction_Fz_N"] == pytest.approx(-F, rel=1e-6)


def test_g0_mechanics_iron_entry_is_loaded():
    """The declared change: the G0 design with a saturated knee core in a solenoid (supported along z) now loads the
    core with its magnetic loads (traction and interior stress). Its stresses, zero before (no load reached the core),
    are now of the order of the magnetic pressure B^2 / (2 mu0) at its ends."""
    d = json.loads((ROOT / "tests" / "g0" / "designs" / "mechanics_iron_axi.json").read_text("utf-8"))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        res = axmp.Design(d).solve(tmp, verbose=0)
        mech = res.data["mechanics"]
        core = mech["regions"]["core"]
        print("core von Mises", core["von_mises_max_Pa"], "loaded", mech["magnetic_traction_bodies"])
        assert mech["magnetic_traction_bodies"] == ["core"]
        assert core["von_mises_max_Pa"] > 1e4


@pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")
def test_3d_sphere_applied_load_is_the_vacuum_traction(solve):
    """3D knee sphere in a uniform field plus a gradient, fully supported: the resultant of the mechanics' magnetic
    load is the body's reported force (the volume form, F_N): the surface Maxwell traction plus the correction of its
    resultant to the reported force and torque (mechanics.checks.magnetic_net_load; the interior term adds
    none), within the force tolerance G m; the reactions balance it. Measured at order 2 (lr8): applied minus F_N
    below 3e-15 of |F_N|; the surface form F_surface_N differs from F_N by (-17.9, -26.7, -86.3) N, the traction's
    discretization error that the correction removes from the net load."""
    res = solve("3d_mech_ball")
    mech = res.data["mechanics"]
    f = C.magnetic_force_3d(res, "ball")
    app = mech["checks"]["applied_F_N"]
    print("applied", app, "surface", f["F_surface_N"], "eggshell", f["F_N"])
    assert mech["magnetic_traction_bodies"] == ["ball"]
    for k in range(3):
        assert app[k] == pytest.approx(f["F_N"][k], rel=TOL_RESULTANT, abs=1e-6 * abs(f["F_N"][2]))
    F_ref = C.ref_sphere_gradient("knee", 1.0)["Fz_N"]
    assert C.rel(app[2], F_ref) < 5e-2  # the surface form at order 2 (main: -2.8 %)
    tot = mech["checks"]["reaction_total_F_N"]
    assert tot[2] == pytest.approx(-app[2], rel=1e-6)



# ------------------------------------------------------------------------------- iron in a toroidal field
@pytest.mark.parametrize("NI", [500.0, 5.0e4])
def test_ring_core_interior_stress_uses_the_law(tmp_path, NI):
    """A knee-law ring core in the toroidal field of an enclosing winding (no poloidal static field): H = NI / (2 pi r)
    exactly, B = B(H) of the law, and tau_hoop = H B - mu0 H^2 / 2, tau_rr = tau_zz = -mu0 H^2 / 2 (the dipole form).
    At 5e4 ampere-turns the core is saturated (B 2.078 T at r = 0.125 m: tau_hoop 129 743 Pa, tau_rr -2546.5 Pa);
    taking H from the nominal mu_r gave 3434.5 Pa and -1.72 Pa."""
    d = C.design("axi_toroid_50000")
    d["windings"][0]["ampere_turns"] = NI
    d["materials"]["fe"]["mechanical"] = dict(C._mc.MECH_IRON)
    d["mechanics"] = {"cooldown": False, "supports": [{"fix": "z", "region": "core"}]}
    res = axmp.Design(d).solve(str(tmp_path / f"toroid_{NI:g}"), verbose=0)
    mu_r, B_sat = d["materials"]["fe"]["mu_r"], d["materials"]["fe"]["B_sat"]
    H_sat = B_sat / (C.MU0 * mu_r)
    r = [0.11, 0.125, 0.14]
    m = res.sample_mech(r, [0.0] * 3)
    for i, ri in enumerate(r):
        H = NI / (2 * math.pi * ri)
        B = C.MU0 * mu_r * H if H <= H_sat else B_sat + C.MU0 * (H - H_sat)
        print(NI, ri, "tau_hoop", m["tau_hoop"][i], H * B - 0.5 * C.MU0 * H * H, "tau_rr", m["tau_rr"][i])
        assert m["tau_hoop"][i] == pytest.approx(H * B - 0.5 * C.MU0 * H * H, rel=TOL_TAU_TOROIDAL)
        assert m["tau_rr"][i] == pytest.approx(-0.5 * C.MU0 * H * H, rel=TOL_TAU_TOROIDAL)
        assert m["tau_zz"][i] == pytest.approx(-0.5 * C.MU0 * H * H, rel=TOL_TAU_TOROIDAL)
    if NI == 5.0e4:
        assert m["tau_hoop"][1] == pytest.approx(129743.1, rel=1e-6)
        assert m["tau_rr"][1] == pytest.approx(-2546.479, rel=1e-6)


# ------------------------------------------------------------------------------- net loads corrected to the force
def ball_in_gradient_with_mechanics(B0: float, mesh: str) -> dict:
    d = C.design(f"axi_ball_knee_{B0:g}_{mesh}")
    d["materials"]["knee"]["mechanical"] = dict(C._mc.MECH_IRON)
    d["mechanics"] = {"supports": [], "cooldown": False}
    return d


@pytest.mark.parametrize("B0", [0.3, 1.0])
def test_isolated_body_in_a_gradient_net_load_is_its_force(tmp_path, B0):
    """A free knee sphere in the gradient (its force G m is not zero, so the correction matters): the mechanics' applied
    load is the reported force (the volume form) and not the traction's resultant (the surface form), the correction is
    the difference, and it falls under refinement (0.3 T: -8.48 N to -3.29 N, 1 T: 3.78 N to -2.09 N, against load
    scales of 1e4 and 9e4 N)."""
    corr = {}
    for mesh in ("coarse", "fine"):
        res = axmp.Design(ball_in_gradient_with_mechanics(B0, mesh)).solve(str(tmp_path / mesh), verbose=0)
        f = res.data["forces"]["iron:ball"]
        ch = res.data["mechanics"]["checks"]
        (net,) = ch["magnetic_net_load"]
        print(mesh, "applied", ch["applied_Fz_N"], "force", f["Fz_N"], "surface", f["Fz_surface_N"], net)
        assert net["bodies"] == ["iron:ball"] and net["regions"] == ["ball"]
        assert ch["applied_Fz_N"] == pytest.approx(f["Fz_N"], rel=TOL_RESULTANT)
        assert net["force_Fz_N"] == f["Fz_N"]
        assert net["applied_surface_Fz_N"] == pytest.approx(f["Fz_surface_N"], rel=1e-12)
        assert net["correction_Fz_N"] == pytest.approx(f["Fz_N"] - f["Fz_surface_N"], rel=1e-9)
        # info from 1e-3 to 1e-2 of the load scale, a warning above (both carry the ratio)
        ratio = abs(net["correction_Fz_N"]) / net["axial_load_scale_N"]
        found = [x for x in res.data.get("findings", []) if x["code"] == "mechanics.net_load_correction"]
        warned = any(w.startswith("mechanics.net_load_correction") for w in res.data["warnings"])
        assert warned == (ratio > 1e-2)
        assert [x["kind"] for x in found] == ([] if ratio <= 1e-3 else ["warning" if ratio > 1e-2 else "info"])
        assert all(x["details"]["ratio"] == pytest.approx(ratio, rel=1e-9) for x in found)
        corr[mesh] = net["correction_Fz_N"]
    assert abs(corr["fine"]) < (0.5 if B0 == 0.3 else 1.0) * abs(corr["coarse"])


def core_in_shell_with_mechanics(B0: float = 3.0, h: float = 0.005) -> dict:
    """A superconducting sphere (r 0.05 m) bonded inside a knee-law iron shell (to r 0.08 m), both structural, in the
    gradient: a cluster of touching bodies with no contact line."""
    mc = C._mc
    mats = {"fe": dict(mc.KNEE, mechanical=dict(mc.MECH_IRON)),
            "nbm": {"kind": "superconductor", "mechanical": dict(mc.MECH_IRON)}}
    regs = [{"name": "shell", "shape": mc.full_disk(0.0, 0.08), "material": "fe", "mesh_size": h, "surface_size": h},
            {"name": "core", "shape": mc.full_disk(0.0, 0.05), "material": "nbm", "mesh_size": h, "surface_size": h}]
    return mc.axi("core_shell", mats, regs, h, mc.expand_gradient(mc.gradient_grid(B0, mc.G)),
                  mechanics={"supports": [], "cooldown": False})


def test_superconductor_bonded_to_iron_loads(tmp_path):
    """The superconductor's face bonded to the iron carries mu0 |H_t|^2 / 2 of the iron's field, the stress its force
    uses, so its applied pressure adds up to its force (the surface form; the iron's face carries the opposite load);
    the bonded pair's net load is the cluster's total (the volume form around both). With |B|^2 / (2 mu0) of the iron's
    field the superconductor's load would be mu_r^2 larger."""
    res = axmp.Design(core_in_shell_with_mechanics()).solve(str(tmp_path / "core_shell"), verbose=0)
    f = res.data["forces"]
    (c,) = f["clusters"]
    ch = res.data["mechanics"]["checks"]
    (p,) = ch["magnetic_pressure_net_load"]
    (net,) = ch["magnetic_net_load"]
    print("pressure", p, "net", net, "cluster", c["Fz_N"], "applied", ch["applied_Fz_N"])
    assert p["body"] == "core"
    assert p["applied_Fz_N"] == pytest.approx(f["superconductor:core"]["Fz_N"], rel=1e-9)
    assert sorted(net["bodies"]) == ["iron:shell", "superconductor:core"]
    assert net["applied_surface_Fz_N"] == pytest.approx(c["bodies_Fz_sum_N"], rel=1e-9)
    assert ch["applied_Fz_N"] == pytest.approx(c["Fz_N"], rel=TOL_RESULTANT)
    assert abs(net["correction_Fz_N"]) < 1e-3 * net["axial_load_scale_N"]
