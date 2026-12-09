"""Energies, co-energies, the interaction potential and forces with nonlinear magnetic laws in the axisymmetric
engine (docs/design_format.md, "Energies and forces with magnetic materials").

Outputs under test:

* `static.poloidal.interaction_potential_J`, with a background:
  Pi_c = int [w(B_tot) - nu0 |B_bg|^2 / 2 - nu0 B_bg . curl u] - int J . (u + A_bg), over all space, the elements of
  superconducting bodies included, the gauge mass excluded, plus I_c Lambda_c for each persistent circuit (the
  Lagrangian at the solution). Minus its derivative under a rigid displacement of the device is the force at fixed
  currents, fixed linkages and fixed fluxoids. `interaction_potential_parts` gives `exterior_J` (beyond the exterior
  map's radius) and `superconductors_J` (the superconductors' elements, int nu0 |B_bg|^2 / 2) as separate numbers.
* `static.poloidal.coenergy_J` and `static.toroidal.coenergy_J` without a background: int (H . B - w).
* Forces on magnetic bodies in contact: the surface Maxwell stress on vacuum faces plus the virtual-gap traction on
  contact faces (the stress of an infinitesimal vacuum gap with the bodies' B_n and H_t; H_t from the
  lower-permeability side, the two-sided difference reported).

References are independent of the engine: benchmarks/force_energy_reference.py (closed forms, the dual
scalar-potential solver) and resolved-gap sweeps of the same engine's isolated-body forces, extrapolated to contact.
Virtual work is evaluated on a fixed mesh: in the background B_z = B0 + G z, B_r = -G r / 2, moving the device by d
along z is the same as changing B0 by G d, so F_z = -G dPi_c/dB0 (central difference, same mesh).

Tolerances: each states the ceiling (from the reference's or the discretization's error budget) and the value
measured on main's force paths where they exist; the implementer replaces each ceiling by ten times the value
measured on lr7 with the implementation, under the ceiling, and records the measured value here.
"""
from __future__ import annotations

import math
import os

import _forces_energy_cases as C
import axionmultiphysics as axmp
import pytest

MU0 = C.MU0
SLOW = pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="slow (set AXMP_SLOW=1)")
A = 0.1
V = 4 * math.pi * A ** 3 / 3
R_DOMAIN = 0.5

_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("forces_energy_axi")

    def run(cid: str, B0: float | None = None, d: dict | None = None, tag: str = ""):
        key = (cid, B0, tag)
        if key not in _SOLVED:
            if d is None:
                _SOLVED[key] = C.solve(axmp, cid, root, B0=B0, tag=tag)
            else:
                _SOLVED[key] = axmp.Design(d).solve(str(root / (cid + tag)), verbose=0)
        return _SOLVED[key]

    return run


def n_elements(res) -> int:
    return int(res.data["mesh"]["elements"])


# Tolerances (relative): ten times the value measured with the implementation on lr8 (the same in the MPI and the
# sequential build), under the ceiling of the test design (in brackets); where ten times the measurement exceeds the
# ceiling the ceiling stays; a round-off identity has the floor 1e-12.
TOL_PI = 3e-4          # Pi_c against the closed form / dual solver (an energy: O(h^2p)); measured 3.0e-5 (coarse),
#                        1.6e-5 (fine) [2e-3]
TOL_PI_EXTERIOR = 5e-4  # the exterior part beyond the domain radius against the dipole's closed form; measured 5.1e-5
#                         [2e-2]
TOL_FORCE_ISOLATED = 5e-4  # the force on an isolated body (the volume form) against G m: measured 1.6e-5; against the
#                            converged 2457.29 N of the iron next to a superconductor (bound 2 TOL): 8.5e-5 [2e-2]
TOL_VW = 2.5e-4        # virtual work (-G dPi_c/dB0 on a fixed mesh) against G m; measured 2.4e-5 [5e-3]
TOL_VW_MAXWELL = 1.5e-3  # virtual work against the force on the same mesh; measured 1.4e-5 (spheres), 1.5e-4 of the
#                          parts' sum (device on a driven circuit) [2e-2]
TOL_SC = 2.7e-3        # superconductor force against the closed form: measured 1.7e-5; the closure next to iron:
#                        2.7e-4; against the converged 2457.29 N (bound 2 TOL): 3.5e-4 [2e-2]
TOL_CONTACT = 2.5e-2   # virtual-gap force at a contact against its closed form; measured 2.5e-3 (the cone's rest),
#                        contact parts 2.7e-5 [3e-2]
TOL_SWEEP = 1e-2       # resolved-gap sweep extrapolated to contact against the closed form (split sphere); measured
#                        2.5e-3 (0.3 T) and 1.4e-3 (1 T) [1e-2]
TOL_IDENTITY = 1e-12   # W + W' = I Lambda; measured 2.4e-14 (a round-off identity) [1e-7]
TOL_PI_LAYER = 2.5e-4  # Pi_c of a thin layer against the thick shell's closed form; measured 1.3e-5 (mu_r 2), 2.2e-5
#                        (mu_r 10); the same shell meshed: 1.2e-8, 8.0e-8 [1e-3]
TOL_NET_CURRENT = 2e-3  # virtual work against the force of a ring with a net current, relative to I pi R^2 G; measured
#                         4.4e-4 (0.137 N; 0.022 N at half the mesh size) [2e-3]
TOL_COENERGY = 6.5e-4  # W' - W of the ring core against its closed form; measured 6.5e-5 (NI 1200) [2e-3]


def poloidal(res):
    return C.poloidal(res)


# ---------------------------------------------------------------- 1. Pi_c of a sphere in a uniform background
@pytest.mark.parametrize("law,B0", [("knee", 0.3), ("knee", 0.668), ("knee", 1.0), ("knee", 3.0),
                                    ("linear10", 1.0), ("superconductor", 1.0)])
def test_interaction_potential_sphere_uniform(solve, law, B0):
    """Pi_c(B0) = -V int_0^B0 M(b) db (the knee sphere, below, at and far above the knee); the linear sphere's
    -(1/2) int M . B_bg; the superconducting sphere's (3/4) V B0^2 / mu0 with its own elements included. The exterior
    part beyond the exterior map's radius is the dipole's mu0 m^2 / (12 pi R^3); the superconductors' part is
    V B0^2 / (2 mu0) for the superconductor and 0 otherwise. energy_J keeps its meaning (D1)."""
    res = solve(f"axi_ball_uniform_{law}_{B0:g}")
    if law == "knee":
        ref = C.ref_knee_uniform(B0)
        Pi_ref, m = ref["interaction_potential_J"], ref["moment_A_m2"]
    else:
        r = C.fer.linear_sphere_harmonic(10.0 if law == "linear10" else 0.0, A, {1: B0})
        Pi_ref, m = r["interaction_potential_J"], r["moment_A_m2"]
    Pi = C.pi_c(res)
    print(law, B0, "Pi_c", Pi, "reference", Pi_ref, "rel", C.rel(Pi, Pi_ref))
    assert C.rel(Pi, Pi_ref) < TOL_PI
    parts = C.pi_parts(res)
    assert parts["exterior_radius_m"] == pytest.approx(R_DOMAIN, rel=1e-12)
    ext = C.fer.dipole_exterior_energy(m, R_DOMAIN)
    print("exterior part", parts["exterior_J"], "dipole", ext)
    assert C.rel(parts["exterior_J"], ext) < TOL_PI_EXTERIOR
    sc_ref = V * B0 ** 2 / (2 * MU0) if law == "superconductor" else 0.0
    assert parts["superconductors_J"] == pytest.approx(sc_ref, rel=TOL_PI, abs=1e-9 * abs(Pi_ref))
    if law == "knee":
        assert poloidal(res)["energy_J"] is None  # D1 unchanged
    else:
        assert isinstance(poloidal(res)["energy_J"], float)
    assert "coenergy_J" not in poloidal(res)


# ---------------------------------------------------------------- 2. Pi_c in a gradient; 3. virtual work
GRADIENT_CASES = [("knee", 0.3), ("knee", 0.68), ("knee", 1.0), ("table", 0.3), ("table", 1.0),
                  ("linear10", 0.3), ("linear10", 1.0), ("superconductor", 0.3), ("superconductor", 1.0)]
DB0 = 0.002  # central-difference step of B0 (a rigid shift of 4 mm at G = 0.5 T/m)


@pytest.mark.parametrize("law,B0", GRADIENT_CASES)
@pytest.mark.parametrize("mesh", ["coarse", "fine"])
def test_interaction_potential_sphere_gradient(solve, law, B0, mesh):
    """Pi_c of a sphere in B_z = B0 + G z against the dual solver (knee, table) or the exact linear formula
    (linear, superconductor; for the superconductor with its elements included, superconductors_J reported)."""
    res = solve(f"axi_ball_{law}_{B0:g}_{mesh}")
    ref = C.ref_sphere_gradient(law, B0)
    Pi = C.pi_c(res)
    print(law, B0, mesh, "Pi_c", Pi, "reference", ref["interaction_potential_J"],
          "rel", C.rel(Pi, ref["interaction_potential_J"]))
    assert C.rel(Pi, ref["interaction_potential_J"]) < TOL_PI
    if law == "superconductor":
        assert C.rel(C.pi_parts(res)["superconductors_J"], ref["superconductor_part_J"]) < TOL_PI


@pytest.mark.parametrize("law,B0", GRADIENT_CASES)
@pytest.mark.parametrize("mesh", ["coarse", "fine"])
def test_virtual_work_against_maxwell_and_closed_form(solve, law, B0, mesh):
    """F_z = -G dPi_c/dB0 on a fixed mesh (a rigid shift of the body) against G m (exact for any body in a
    background of constant gradient) and against the body's Maxwell force on the same mesh (surface form for
    magnetic bodies; the converged superconductor force for the superconductor)."""
    cid = f"axi_ball_{law}_{B0:g}_{mesh}"
    G = C.params(cid)["G"]
    rp, r0, rm = solve(cid, B0 + DB0), solve(cid), solve(cid, B0 - DB0)
    assert n_elements(rp) == n_elements(r0) == n_elements(rm)  # one mesh
    F_vw = -G * (C.pi_c(rp) - C.pi_c(rm)) / (2 * DB0)
    F_ref = C.ref_sphere_gradient(law, B0)["Fz_N"]
    F_mx = C.sc_force_2d(r0, "ball") if law == "superconductor" else C.magnetic_force_2d(r0, "ball")["Fz_N"]
    print(law, B0, mesh, "virtual work", F_vw, "Maxwell", F_mx, "G m", F_ref)
    assert C.rel(F_vw, F_ref) < TOL_VW
    assert C.rel(F_mx, F_ref) < (TOL_SC if law == "superconductor" else TOL_FORCE_ISOLATED)
    assert C.rel(F_vw, F_mx) < TOL_VW_MAXWELL


# ---------------------------------------------------------------- 4. the int J . A_bg term
def test_winding_interaction_potential_is_linear_in_B0(solve):
    """A winding without magnetic material: Pi_c(B0) = Pi_self - m B0 exactly (m = NI pi (r0^2 + r0 r1 + r1^2) / 3),
    so Pi_c(1.0) - Pi_c(0.5) on one mesh isolates -int J . A_bg = -m (0.5 T) (the plant 'int J . A_bg omitted'
    gives 0)."""
    p = C.params("axi_winding_uniform_0.5")
    m = C.fer.winding_moment(p["r"], p["NI"])
    a, b = solve("axi_winding_uniform_0.5"), solve("axi_winding_uniform_0.5", B0=1.0)
    d = C.pi_c(b) - C.pi_c(a)
    print("Pi_c difference", d, "-m dB0", -m * 0.5)
    assert d == pytest.approx(-m * 0.5, rel=1e-6)


def test_winding_force_in_gradient_by_virtual_work(solve):
    """In B_z = B0 + G z the winding feels F_z = G m: its J x B force and -G dPi_c/dB0 on a fixed mesh."""
    cid = "axi_winding_gradient_0.5"
    p = C.params(cid)
    m = C.fer.winding_moment(p["r"], p["NI"])
    rp, r0, rm = solve(cid, 0.5 + DB0), solve(cid), solve(cid, 0.5 - DB0)
    F_vw = -p["G"] * (C.pi_c(rp) - C.pi_c(rm)) / (2 * DB0)
    F_jxb = r0.data["forces"]["w"]["Fz_N"]
    print("virtual work", F_vw, "J x B", F_jxb, "G m", p["G"] * m)
    assert F_vw == pytest.approx(p["G"] * m, rel=1e-6)
    assert F_jxb == pytest.approx(p["G"] * m, rel=1e-4)  # measured on main: 6.4e-6


# ---------------------------------------------------------------- 5. circuits: fixed linkage and fixed current
@pytest.mark.parametrize("ckind", ["persistent", "current"])
def test_device_on_a_circuit_virtual_work(solve, ckind):
    """An iron sphere and a winding on a circuit move together in B_z = B0 + G z (B0 = 0.79, 0.80, 0.81 on one
    mesh). The total force on the device (the winding's J x B plus the iron's Maxwell force) equals
    -G dPi_c/dB0. With the persistent circuit (linkage held at 1.5 Wb) Pi_c is the Lagrangian; the fixed-current
    formula would add -Lambda_c dI_c/dd, which this case makes large."""
    ids = [f"axi_device_{ckind}_{b:g}" for b in (0.79, 0.8, 0.81)]
    rm, r0, rp = (solve(i) for i in ids)
    assert n_elements(rp) == n_elements(r0) == n_elements(rm)
    G, dB = C.params(ids[1])["G"], 0.01
    F_vw = -G * (C.pi_c(rp) - C.pi_c(rm)) / (2 * dB)
    fw = r0.data["forces"]["w"]
    F_tot = fw["Fz_N"] + C.magnetic_force_2d(r0, "ball")["Fz_N"]
    floor = abs(fw.get("Fz_self_N", 0.0))
    # only a persistent circuit is an unknown of the axisymmetric solve (static.poloidal.solver.circuits); a driven
    # circuit's windings are fixed sources there and have no record
    circ = C.circuit_2d(r0) if ckind == "persistent" else None
    scale = abs(fw["Fz_N"]) + abs(C.magnetic_force_2d(r0, "ball")["Fz_N"])  # the total is a difference of the parts
    print(ckind, "virtual work", F_vw, "J x B + Maxwell", F_tot, "self-force floor", floor, "circuit", circ)
    assert abs(F_vw - F_tot) < TOL_VW_MAXWELL * scale + floor
    if ckind == "persistent":
        I = [C.circuit_2d(r)["current_A"] for r in (rm, rp)]
        lagrange_term = 1.5 * abs(I[1] - I[0]) / (2 * dB) * G  # |Lambda dI/dd|
        print("Lagrangian term's derivative", lagrange_term)
        assert lagrange_term > 10 * TOL_VW_MAXWELL * scale  # the case has teeth against the plant (main: 2383 N
        #                                                     against a total of 280 N and parts of 1329 and 1609 N)


# ---------------------------------------------------------------- 6-8. contacts: the virtual gap
@pytest.mark.parametrize("B0", [0.3, 1.0])
def test_split_sphere_contact_force(solve, B0):
    """Two half balls in contact across a uniform field: the gap-opening force -pi a^2 mu0 M^2 / 4 (closed form;
    the sphere's interior is uniform for any law), equal and opposite on the halves; its contact part
    -pi a^2 B_in^2 / (2 mu0) and its curved-face part separately; the contact bookkeeping."""
    res = solve(f"axi_split_{B0:g}_0mm")
    ref = C.ref_split(B0)["across_field"]
    up, lo = C.magnetic_force_2d(res, "upper"), C.magnetic_force_2d(res, "lower")
    print(B0, "upper", up, "lower", lo["Fz_N"], "closed form", ref["closed_form_N"])
    assert C.rel(up["Fz_N"], ref["closed_form_N"]) < TOL_CONTACT
    assert C.rel(-lo["Fz_N"], ref["closed_form_N"]) < TOL_CONTACT
    assert "virtual gap" in up["method"]
    c = up["contact"]["lower"]
    assert C.rel(c["Fz_N"], ref["contact_face_N"]) < TOL_CONTACT
    assert c["length_m"] == pytest.approx(A, rel=1e-6)          # the flat face, r from 0 to a
    assert 0 <= c["Ht_jump_relative"] < 0.05
    assert not any("is not reliable" in w and "upper" in w for w in res.data["warnings"])


@pytest.mark.parametrize("B0", [0.3, 1.0])
def test_cone_split_contact_force(solve, B0):
    """A sphere cut by the cone theta = 45 degrees, the pieces in contact in a uniform field: on the cone B_n and the
    tangential H_in are both nonzero, so the gap traction differs from the vacuum formula with the material's B_t
    (what main computes on such faces). The polar piece's axial force against the closed form (curved cap by
    quadrature, cone in closed form), equal and opposite on the rest; contact length a."""
    res = solve(f"axi_cone_{B0:g}")
    ref = next(r for r in C.record()["cone_split_knee"] if abs(r["B0_T"] - B0) < 1e-12)
    pol, rest = C.magnetic_force_2d(res, "polar"), C.magnetic_force_2d(res, "rest")
    print(B0, "polar", pol, "rest", rest["Fz_N"], "closed form", ref["Fz_polar_piece_N"], "material side",
          ref["material_side_N"])
    assert C.rel(pol["Fz_N"], ref["Fz_polar_piece_N"]) < TOL_CONTACT
    assert C.rel(-rest["Fz_N"], ref["Fz_polar_piece_N"]) < TOL_CONTACT
    c = pol["contact"]["rest"]
    assert c["length_m"] == pytest.approx(A, rel=1e-6)
    assert C.rel(c["Fz_N"], ref["contact_face_N"]) < TOL_CONTACT
    assert 0 <= c["Ht_jump_relative"] < 0.05


def aitken(F):
    """Extrapolation to g = 0 of three values at gaps g, g/2, g/4 (F ordered from the largest gap) that approach their
    limit as c g^alpha: returns (limit, alpha)."""
    d1, d2 = F[1] - F[0], F[2] - F[1]
    rho = d2 / d1
    return F[2] + d2 * rho / (1 - rho), math.log2(1 / rho)


@pytest.mark.parametrize("B0", [0.3, 1.0])
def test_split_sphere_resolved_gaps_converge_to_the_closed_form(solve, B0):
    """The reference sweep (isolated halves, whose forces need no contact treatment): gaps of 0.125 to 4 mm. The force
    approaches its contact value as g^alpha with alpha ~ 0.77 (the field at the gap's mouth), not as a polynomial:
    a quadratic through 0.5-4 mm misses the closed form by 1.3-2 %. Aitken's extrapolation over g = 0.5, 0.25,
    0.125 mm reaches it (measured on main: 0.32 % at 0.3 T, 0.18 % at 1 T; alpha 0.77 both): the evidence that the
    virtual-gap force is the limit of resolved gaps."""
    gaps = [0.0005, 0.00025, 0.000125]
    F = [C.magnetic_force_2d(solve(f"axi_split_{B0:g}_{g * 1000:g}mm"), "upper")["Fz_N"] for g in gaps]
    F0, alpha = aitken(F)
    ref = C.ref_split(B0)["across_field"]["closed_form_N"]
    print(B0, "sweep", list(zip(gaps, F)), "Aitken", F0, "alpha", alpha, "closed form", ref, "rel", C.rel(F0, ref))
    assert C.rel(F0, ref) < TOL_SWEEP
    assert 0.5 < alpha < 1.0


POTCORE_LAWS = ["linear30", "knee15"]
POTCORE_GAPS = [0.002, 0.001, 0.0005, 0.00025, 0.000125, 0.0000625]


def potcore_sweep(solve, law):
    """The armature's force at gaps of 2 mm down to 62.5 um (a named vacuum region fills the gap with elements of
    g / 2; halving them changes the smallest gaps' forces by 3e-5 (mu_r 30) and 7e-4 (saturated) on main)."""
    F = [C.magnetic_force_2d(solve(f"axi_potcore_{law}_{g * 1e3:g}mm"), "lid")["Fz_N"] for g in POTCORE_GAPS]
    F0, alpha = aitken(F[-3:])
    return F, {"lower": abs(F[-1]), "upper": abs(F0), "alpha": alpha}


@pytest.mark.parametrize("law", POTCORE_LAWS)
def test_potcore_sweep_regime(solve, law):
    """The closed-circuit sweep (isolated armature, no contact treatment). The armature is pulled harder as the gap
    closes, all the way down; the circuit form F0 / (1 + g / g_c)^2 fitted on the gaps of 0.25-2 mm gives g_c far
    above the smallest gap (g << L / mu_r: measured g_c 2.3 mm at mu_r = 30, 6.6 mm saturated), so the sweep is
    in the regime where it can approach contact; near contact the approach is a fractional power (the field at the
    sharp edge of the post), alpha ~ 0.4 (mu_r 30) and 0.65 (saturated) on main, so neither that form nor a
    polynomial extrapolates it, and the sweep brackets the contact force instead (next test)."""
    F, b = potcore_sweep(solve, law)
    fit = C.fer.gap_fit(POTCORE_GAPS[:4], F[:4])
    print(law, "sweep", list(zip(POTCORE_GAPS, F)), "fit", fit, "bracket", b)
    assert all(f < 0 for f in F)
    assert all(abs(F[i + 1]) > abs(F[i]) for i in range(len(F) - 1))
    assert fit["g_c_m"] > 10 * POTCORE_GAPS[-1]
    assert 0.2 < b["alpha"] < 1.0


@pytest.mark.parametrize("law", POTCORE_LAWS)
def test_potcore_contact_against_the_sweep(solve, law):
    """The armature at contact (virtual gap on the tops of the post and the wall; vacuum faces elsewhere) lies in the
    sweep's bracket: at least the smallest gap's force (less 1 %: the sweep approaches contact monotonically) and at
    most Aitken's extrapolation with the observed exponent (plus 2 %; the ratio of successive differences falls
    towards contact, so the extrapolation overestimates). Measured on main, whose 2D code loads such faces with the
    vacuum formula and the material's own field: 56.74 N (mu_r 30), below the bound 57.29 N (the sweep reaches
    57.87 N at 62.5 um); 3032 N saturated, inside [2969, 3237] N. The contact length is 0.03 m (post 0.02, wall
    0.01)."""
    _, b = potcore_sweep(solve, law)
    res = solve(f"axi_potcore_{law}_0mm")
    lid = C.magnetic_force_2d(res, "lid")
    print(law, "contact", lid, "bracket", b)
    assert 0.99 * b["lower"] <= -lid["Fz_N"] <= 1.02 * b["upper"]
    assert set(lid["contact"]) == {"cup"}
    assert lid["contact"]["cup"]["length_m"] == pytest.approx(0.02 + 0.01, rel=1e-6)


@SLOW
@pytest.mark.parametrize("law", POTCORE_LAWS)
def test_potcore_contact_line_refinement(solve, law):
    """The contact line (the armature's contact faces meeting its vacuum faces at the post's edge r = 0.02 and the
    wall's inner edge r = 0.05) carries the field singularity of the sharp edge: the contact force on the surface
    size halved stays in the sweep's bracket and within 3 % of the default mesh's (main's material-side value moves
    by 0.8 % and 0.4 % per halving)."""
    _, b = potcore_sweep(solve, law)
    cid = f"axi_potcore_{law}_0mm"
    d = C.design(cid)
    for r in d["regions"]:
        if "surface_size" in r:
            r["surface_size"] /= 2
    d["mesh"]["surface_size"] /= 2
    a = -C.magnetic_force_2d(solve(cid), "lid")["Fz_N"]
    h = -C.magnetic_force_2d(solve(cid, d=d, tag="_half"), "lid")["Fz_N"]
    print(law, "h", a, "h/2", h, "bracket", b)
    assert 0.99 * b["lower"] <= h <= 1.02 * b["upper"]
    assert abs(a - h) < 0.03 * h


# ---------------------------------------------------------------- 9. co-energy
@pytest.mark.parametrize("NI", [500.0, 1200.0, 5.0e4])
def test_toroid_coenergy_minus_energy(solve, NI):
    """Ring core in the toroidal field of an enclosing winding: H = NI / (2 pi r) whatever the material, and vacuum
    and the winding contribute the same to W and W', so coenergy_J - energy_J = int_core (w* - w) dV in closed
    form (below the knee 0; the saturation front at r = 0.12 m for NI = 1200; saturated throughout at 5e4).
    energy_J is int w(B) already (the linear solve's (1/2) int H . B plus int_iron (w - B H / 2)); the co-energy
    needs the same correction with w* (taking (1/2) int H . B for it gives half the difference)."""
    res = solve(f"axi_toroid_{NI:g}")
    tor = res.data["static"]["toroidal"]
    ref = C.fer.toroid_energy_coenergy(C.nmr.KneeLaw(1000.0, 2.0), NI, 0.1, 0.15, 0.05)
    d, dref = tor["coenergy_J"] - tor["energy_J"], ref["coenergy_J"] - ref["energy_J"]
    print(NI, "W' - W", d, "closed form", dref, "W", tor["energy_J"], "W'", tor["coenergy_J"])
    if dref == 0:
        assert abs(d) < TOL_COENERGY * tor["energy_J"]
    else:
        assert C.rel(d, dref) < TOL_COENERGY


def test_solenoid_energy_coenergy_identities(solve):
    """Saturating core in a solenoid on a driven circuit (I = 300 A, 1000 turns; no background): W + W' = I Lambda;
    dW'/dI = Lambda and dW/dLambda = I by central differences on one mesh; W' > W in saturation; no
    interaction potential without a background."""
    rm, r0, rp = (solve(f"axi_solenoid_{I:g}") for I in (299.7, 300.0, 300.3))
    assert n_elements(rp) == n_elements(r0) == n_elements(rm)

    def lam(r):  # the driven circuit's linkage: turns x the winding's mean flux per turn
        return 1000 * r.data["windings"]["w"]["flux_per_turn_Wb"]

    W, Wc = poloidal(r0)["energy_J"], poloidal(r0)["coenergy_J"]
    print("W", W, "W'", Wc, "I Lambda", 300.0 * lam(r0))
    assert W + Wc == pytest.approx(300.0 * lam(r0), rel=TOL_IDENTITY)
    assert Wc > W
    dWc = (poloidal(rp)["coenergy_J"] - poloidal(rm)["coenergy_J"]) / 0.6
    dW = (poloidal(rp)["energy_J"] - poloidal(rm)["energy_J"]) / (lam(rp) - lam(rm))
    print("dW'/dI", dWc, "Lambda", lam(r0), "dW/dLambda", dW)
    assert dWc == pytest.approx(lam(r0), rel=1e-5)
    assert dW == pytest.approx(300.0, rel=1e-5)
    assert "interaction_potential_J" not in poloidal(r0)


# ---------------------------------------------------------------- 10. superconductor next to iron
@pytest.mark.parametrize("mesh", ["coarse", "fine"])
def test_superconductor_next_to_iron_closure(solve, mesh):
    """A superconducting sphere next to a saturating iron sphere in a uniform 1 T background: a uniform field exerts
    no net force on the device, so the superconductor's force (the converged method) and the iron's close; both
    against the converged axisymmetric value 2457.29 N (docs/physics/forces.md, "Accuracy, measured": order 2 at 4,
    2 and 1 mm and order 3 agree to five digits; the surface-form reference used before, +2453 N, was 0.17 % low)."""
    res = solve(f"axi_sc_next_to_iron_{mesh}")
    fs, fi = C.sc_force_2d(res, "scball"), C.magnetic_force_2d(res, "ball")["Fz_N"]
    print(mesh, "superconductor", fs, "iron", fi)
    assert abs(fs + fi) < TOL_SC * abs(fi)
    assert C.rel(fi, -2457.29) < TOL_FORCE_ISOLATED * 2
    assert C.rel(fs, 2457.29) < TOL_SC * 2


# ---------------------------------------------------------------- 11. Pi_c of a thin magnetic layer; a net current
@pytest.mark.parametrize("mu_r", [2.0, 10.0])
def test_interaction_potential_of_a_thin_layer(tmp_path, mu_r):
    """A weakly magnetic thin layer (d = 0.01 m) on the sphere R = 1 m in a uniform 1 T background: Pi_c against
    -(1/2) m B0 of the exact thick shell (inner R - d/2, outer R + d/2). Pi_c includes the layer's excess energy at the
    background alone, the constant that the solve's functional drops (without it: -2.0e-1 and -5.0e-2)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import thin_magnetic_layer as tml
    R, d, B0 = 1.0, 0.01, 1.0
    a, b = R - d / 2, R + d / 2
    q = (a / b) ** 3
    K = (mu_r - 1) * (2 * mu_r + 1) * (1 - q) / ((2 * mu_r + 1) * (mu_r + 2) - 2 * (mu_r - 1) ** 2 * q)
    ref = -0.5 * (4 * math.pi * b ** 3 / MU0 * K * B0) * B0
    res = axmp.Design(tml.sphere_layer(R, d, mu_r, 0.1, 3)).solve(str(tmp_path / "layer"), verbose=0)
    pi = C.pi_c(res)
    print(mu_r, "Pi_c", pi, "-(1/2) m B0", ref)
    assert C.rel(pi, ref) < TOL_PI_LAYER


def test_net_current_ring_virtual_work(solve):
    """A superconducting ring (r 0.08-0.12 m, z +-0.02 m) carrying a prescribed net current I = 2e4 A in the gradient:
    -G dPi_c/dB0 on one mesh against the reported force; the term -I Phi of the net current is 266.6 N of the virtual
    work's -263.5 N swing (without it the virtual work is -266.6 N against the force's +3.16 N). Relative to
    I pi R^2 G (314 N)."""
    G, I, dB = 0.5, 2.0e4, 0.002

    def run(B0):
        d = C.design("axi_ball_superconductor_0.3_coarse", B0)
        d["name"] = "ring_net_current"
        d["regions"] = [{"name": "ring", "material": "nb", "shape": {"rect": {"r": [0.08, 0.12], "z": [-0.02, 0.02]}},
                         "mesh_size": 0.005, "surface_size": 0.005}]
        d["superconductors"] = [{"body": "ring", "azimuthal": {"net_current": I}}]
        return solve("ring_net_current", B0, d=d, tag=f"_B0_{B0:g}")
    rp, r0, rm = run(0.3 + dB), run(0.3), run(0.3 - dB)
    F_vw = -G * (C.pi_c(rp) - C.pi_c(rm)) / (2 * dB)
    F = C.sc_force_2d(r0, "ring")
    scale = I * math.pi * 0.1 ** 2 * G
    print("virtual work", F_vw, "force", F, "scale", scale)
    assert abs(F_vw - F) < TOL_NET_CURRENT * scale


def test_interaction_potential_without_a_background(solve):
    """Without a background a persistent circuit makes the co-energy no force potential (it is the potential at fixed
    currents): Pi_c is reported, the Lagrangian at the solution, which with no driven winding is the energy (the
    potential at fixed linkages); a design driven at a fixed current alone reports the co-energy only."""
    d = C.design("axi_device_persistent_0.8")
    d.pop("background")
    res = solve("device_persistent_no_background", d=d)
    pol = poloidal(res)
    print("Pi_c", pol.get("interaction_potential_J"), "W", pol["energy_J"], "W'", pol.get("coenergy_J"))
    assert pol["interaction_potential_J"] == pytest.approx(pol["energy_J"], rel=1e-9)
    assert "coenergy_J" in pol
    d = C.design("axi_device_current_0.8")
    d.pop("background")
    pol = poloidal(solve("device_current_no_background", d=d))
    assert "interaction_potential_J" not in pol and "coenergy_J" in pol
