"""Energies, the interaction potential and forces with nonlinear magnetic laws in the 3D static engine
(docs/design_format.md, "Energies and forces with magnetic materials"; the axisymmetric counterpart is
tests/test_forces_energy_axi.py, whose docstring states the definitions).

Outputs under test: `static.interaction_potential_J` and `static.interaction_potential_parts` (`exterior_J`: the
mapped shell's elements, `exterior_radius_m`: its inner radius; `superconductors_J`), `static.coenergy_J`, and
`static.forces.magnetic_materials[<region>]` with `F_N` (eggshell for isolated bodies; surface form on vacuum faces
plus the virtual-gap traction on contact faces for bodies in contact), `method`, `F_surface_N` and `contact`
({neighbour: {`F_N`, `area_m2`, `Ht_jump_relative`}}); the superconductors' `F_N` by the converged method.

References: benchmarks/force_energy_reference.py (closed forms; the dual scalar-potential solver). Virtual work on a
fixed mesh: in B_z = B0 + G z, B_r = -G r / 2 a rigid shift by d along z is a change of B0 by G d.
Tolerances: ceilings, replaced by ten times the value measured with the implementation (module docstring of the
axisymmetric file).
"""
from __future__ import annotations

import math
import os

import _forces_energy_cases as C
import axionmultiphysics as axmp
import pytest

pytestmark = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")
SLOW = pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="several 3D solves; set AXMP_SLOW=1")
MU0 = C.MU0
A = 0.1
V = 4 * math.pi * A ** 3 / 3
DB0 = 0.002

_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("forces_energy_3d")

    def run(cid: str, B0: float | None = None):
        key = (cid, B0)
        if key not in _SOLVED:
            _SOLVED[key] = C.solve(axmp, cid, root, B0=B0)
        return _SOLVED[key]

    return run


def n_elements(res) -> int:
    return int(res.data["mesh"]["elements"])


# Tolerances (relative), ceilings; the 3D cases are order 2 (surface size a/2 and a/4). Measured on main at order 2
# (pre-0.3.0 design-note revision, lr7): eggshell force against G m 4.4e-4 to 8.5e-4 (fine), 5.8e-4 (coarse, knee 1 T);
# surface form 0.7-2.8 % (fine), 9.9 % (coarse); the linear sphere's reaction energy 1.4e-3 (fine), i.e. 8.4e-4 of its
# Pi_c; the superconductor's surface pressure -3.2 % (fine); the split sphere's curved faces 1.6 % (main skips the
# contact).
# Measured with the implementation (lr8, one rank): ten times each exceeds its ceiling, so the ceilings stay, except
# TOL_EGG and TOL_EGG_TRANSVERSE, which a sweep of the coarse mesh sets (their comments):
TOL_PI = {"coarse": 2e-2, "fine": 5e-3}  # Pi_c (an energy): coarse 2.4e-3 to 4.5e-3, fine 6.0e-4 to 2.0e-3
TOL_EGG = {"coarse": 5e-3, "fine": 3e-3}  # the one-element (P1) volume form against G m. Coarse: the knee sphere at
#                                           0.3 T with the surface size scaled by 0.9, 0.95, 1, 1.05, 1.1 gave -8.5e-4,
#                                           -2.4e-4, +9.7e-5, +1.46e-3, -4.7e-5 (the ceiling: three times the sweep's
#                                           largest), knee and linear at 1 T 5.8e-4, 4.2e-4; fine 4.4e-4 to 8.5e-4
TOL_EGG_TRANSVERSE = 1e-2  # the transverse components against |G m|: coarse 7.7e-4 to 3.4e-3, fine 2.5e-4 to 7.1e-4
TOL_VW = {"coarse": 2e-2, "fine": 1e-2}  # virtual work against G m: coarse 4.3e-4 to 4.6e-3, fine 6.6e-5 to 2.0e-3
TOL_SC = {"coarse": 4e-2, "fine": 2e-2}  # superconductor force against the closed form: coarse 7.0e-3 (transverse
#                                          8.0e-3), fine 5.0e-4 (transverse 2.5e-3)
TOL_CONTACT = 3e-2   # virtual-gap force against the closed form, relative to |curved part| + |contact part| (the net
#                      force is their difference; it is 0.13 to 5.5 times the net in these cases); measured: across
#                      6.1e-3, along 1.6e-2 (1 T) and 5.2e-3 (3 T) (the along cut is meshed at a/8: at a/4 the curved
#                      half's surface form left 5.3e-2 at 1 T, the contact part 2.9e-3)
TOL_EXTERIOR = 5e-2  # the shell's part against the reaction's closed form: 6.8e-3 (coarse), 1.6e-3 (fine)
TOL_DEVICE = 2e-2   # virtual work against J x B plus the sphere's force, relative to the sum of the parts' magnitudes:
#                     3.0e-3
TOL_RANKS = 1e-9    # Pi_c and its parts on four ranks against one: measured 1e-15
TOL_NET_CURRENT = 2.5e-2  # virtual work against the force of a torus with a net current: measured 9.5e-3 (the net
#                           current's term is 0.21 of the force)


# ---------------------------------------------------------------- Pi_c and virtual work, sphere in a gradient
CASES = [("knee", 0.3), ("knee", 1.0), ("linear10", 1.0), ("superconductor", 1.0)]


@pytest.mark.parametrize("law,B0", CASES)
@pytest.mark.parametrize("mesh", ["coarse", "fine"])
def test_interaction_potential_sphere_gradient(solve, law, B0, mesh):
    """Pi_c against the dual solver (knee) or the exact linear formula; for the linear sphere and the
    superconductor, the shell's part against the reaction's exterior energy beyond the shell's inner radius
    (dipole and quadrupole, closed form); the superconductor's elements included and reported."""
    res = solve(f"3d_ball_{law}_{B0:g}_{mesh}")
    ref = C.ref_sphere_gradient(law, B0)
    Pi = C.pi_c(res, three_d=True)
    print(law, B0, mesh, "Pi_c", Pi, "reference", ref["interaction_potential_J"])
    assert C.rel(Pi, ref["interaction_potential_J"]) < TOL_PI[mesh]
    parts = C.pi_parts(res, three_d=True)
    if law in ("linear10", "superconductor"):
        R = parts["exterior_radius_m"]
        ext = C.fer.linear_sphere_harmonic(10.0 if law == "linear10" else 0.0, A, {1: B0, 2: 0.25},
                                           exterior_radius=R)["exterior_part_J"]
        print("exterior part", parts["exterior_J"], "closed form", ext, "R", R)
        assert C.rel(parts["exterior_J"], ext) < TOL_EXTERIOR
    if law == "superconductor":
        assert C.rel(parts["superconductors_J"], ref["superconductor_part_J"]) < TOL_PI[mesh]
    else:
        assert parts["superconductors_J"] == 0.0


@pytest.mark.parametrize("law,B0", CASES)
@pytest.mark.parametrize("mesh", ["coarse", "fine"])
def test_virtual_work_eggshell_surface_and_closed_form(solve, law, B0, mesh):
    """F_z by virtual work (-G dPi_c/dB0, one mesh), by the eggshell (isolated body) and by the surface form, against
    G m; the superconductor's force by the converged method against -(2 pi a^3 / mu0) B0 G."""
    cid = f"3d_ball_{law}_{B0:g}_{mesh}"
    G = C.params(cid)["G"]
    rp, r0, rm = solve(cid, B0 + DB0), solve(cid), solve(cid, B0 - DB0)
    assert n_elements(rp) == n_elements(r0) == n_elements(rm)
    F_vw = -G * (C.pi_c(rp, True) - C.pi_c(rm, True)) / (2 * DB0)
    F_ref = C.ref_sphere_gradient(law, B0)["Fz_N"]
    print(law, B0, mesh, "virtual work", F_vw, "G m", F_ref)
    assert C.rel(F_vw, F_ref) < TOL_VW[mesh]
    if law == "superconductor":
        F = C.sc_force_3d(r0, "ball")
        print("superconductor force", F)
        assert C.rel(F[2], F_ref) < TOL_SC[mesh]
        assert math.hypot(F[0], F[1]) < TOL_SC[mesh] * abs(F_ref)
    else:
        f = C.magnetic_force_3d(r0, "ball")
        print("eggshell", f["F_N"], "surface", f["F_surface_N"], "method", f["method"])
        assert "eggshell" in f["method"]
        assert C.rel(f["F_N"][2], F_ref) < TOL_EGG[mesh]
        assert math.hypot(f["F_N"][0], f["F_N"][1]) < TOL_EGG_TRANSVERSE * abs(F_ref)
        assert f["layer_min_elements"] == 1.0 and "layer_thickness_m" not in f  # the one-element layer
        assert "contact" not in f or not f["contact"]


@SLOW
@pytest.mark.parametrize("scale", [0.9, 0.95, 1.05, 1.1])
def test_eggshell_under_small_changes_of_the_mesh(tmp_path, scale):
    """The coarse knee sphere at 0.3 T with its surface size scaled by 0.9 to 1.1: the volume form stays within the
    coarse tolerance (it set the tolerance) and its transverse components small."""
    d = C.design("3d_ball_knee_0.3_coarse")
    d["mesh"]["surface_size"] = d["mesh"]["surface_size"] * scale
    res = axmp.Design(d).solve(str(tmp_path / f"scale_{scale:g}"), verbose=0)
    F = C.magnetic_force_3d(res, "ball")["F_N"]
    F_ref = C.ref_sphere_gradient("knee", 0.3)["Fz_N"]
    print(scale, F, C.rel(F[2], F_ref))
    assert C.rel(F[2], F_ref) < TOL_EGG["coarse"]
    assert math.hypot(F[0], F[1]) < TOL_EGG_TRANSVERSE * abs(F_ref)


@pytest.mark.skipif(not os.environ.get("AXMP_MPI"), reason="needs >= 4 MPI slots; set AXMP_MPI=1")
def test_interaction_potential_on_several_ranks(tmp_path):
    """Pi_c integrates the field inside the superconductors' elements, which a body offset applied on one rank only
    would corrupt (8 ranks once gave superconductors_J 3919 J against 707 J on one): the superconducting sphere in the
    gradient on one and on four ranks gives the same Pi_c and parts (measured: equal to 1e-15)."""
    cid = "3d_ball_superconductor_1_coarse"
    one = C.solve(axmp, cid, tmp_path, tag="_r1")
    four = C.solve(axmp, cid, tmp_path, ranks=4, tag="_r4")
    assert four.data["mesh"]["mpi_ranks"] == 4
    assert C.pi_c(four, True) == pytest.approx(C.pi_c(one, True), rel=TOL_RANKS)
    for k in ("superconductors_J", "exterior_J"):
        assert C.pi_parts(four, True)[k] == pytest.approx(C.pi_parts(one, True)[k], rel=TOL_RANKS)


@SLOW
def test_net_current_torus_virtual_work(tmp_path):
    """A superconducting torus (major 0.1 m, minor 0.03 m) carrying a prescribed net current of 2e4 A in the gradient:
    -G dPi_c/dB0 on one mesh against the reported F_z. The term -I alpha of the net current contributes 248.5 N of the
    virtual work; measured difference 11.4 N (0.95 %)."""
    G, I = 0.5, 2.0e4

    def run(B0):
        d = C.design("3d_ball_superconductor_1_coarse", B0)
        d["name"] = "torus_net_current"
        d["regions"] = [{"name": "ring", "material": "nb", "solid": {"torus": {
            "center": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "major": 0.1, "minor": 0.03}}}]
        d["mesh"]["surface_size"] = 0.02
        d["superconductors"] = [{"body": "ring", "azimuthal": {"net_current": I}}]
        return axmp.Design(d).solve(str(tmp_path / f"B{B0:g}"), verbose=0)
    rp, r0, rm = run(1.0 + DB0), run(1.0), run(1.0 - DB0)
    F_vw = -G * (C.pi_c(rp, True) - C.pi_c(rm, True)) / (2 * DB0)
    F = C.sc_force_3d(r0, "ring")[2]
    print("virtual work", F_vw, "force", F)
    assert abs(F_vw - F) < TOL_NET_CURRENT * abs(F)


@SLOW
def test_superconductor_force_converges(solve):
    """The superconductor's force converges under refinement: the fine mesh's error is below the coarse one's
    (the surface pressure alone does not converge)."""
    F_ref = C.ref_sphere_gradient("superconductor", 1.0)["Fz_N"]
    e = [C.rel(C.sc_force_3d(solve(f"3d_ball_superconductor_1_{m}"), "ball")[2], F_ref) for m in ("coarse", "fine")]
    print("errors coarse, fine", e)
    assert e[1] < e[0]


# ---------------------------------------------------------------- the int J . A_bg term and torque
@pytest.mark.parametrize("theta", [30.0, 60.0])
def test_tilted_winding_in_uniform_background(solve, theta):
    """A winding whose axis is tilted by theta from a uniform background: Pi_c(1.0) - Pi_c(0.5) = -m (0.5 T) cos(theta)
    on one mesh (m = NI pi (r0^2 + r0 r1 + r1^2) / 3), and the torque about y from J x B is -m B0 sin(theta)."""
    a, b = solve(f"3d_winding_{theta:g}deg_0.5"), solve(f"3d_winding_{theta:g}deg_1")
    assert n_elements(a) == n_elements(b)
    p = C.params(f"3d_winding_{theta:g}deg_1")
    m = C.fer.winding_moment(p["r"], p["NI"])
    t = math.radians(theta)
    d = C.pi_c(b, True) - C.pi_c(a, True)
    tq = b.data["static"]["forces"]["windings"]["w"]["torque_Nm"]
    print(theta, "Pi_c difference", d, "closed form", -m * 0.5 * math.cos(t), "torque", tq, -m * math.sin(t))
    assert d == pytest.approx(-m * 0.5 * math.cos(t), rel=2e-2)   # the faceted winding's moment
    assert tq[1] == pytest.approx(-m * 1.0 * math.sin(t), rel=2e-2)
    assert C.rel(d / math.cos(t), tq[1] / math.sin(t) * 0.5) < 1e-2  # the same discrete moment both ways


# ---------------------------------------------------------------- persistent circuit
def test_device_with_persistent_circuit_virtual_work(solve):
    """A linear sphere and a winding on a persistent circuit (linkage 1.5 Wb) move together in a gradient: the total
    force (J x B plus the sphere's force) against -G dPi_c/dB0 with Pi_c the Lagrangian."""
    rm, r0, rp = (solve(f"3d_device_persistent_{b:g}") for b in (0.79, 0.8, 0.81))
    assert n_elements(rp) == n_elements(r0) == n_elements(rm)
    G, dB = 2.0, 0.01
    F_vw = -G * (C.pi_c(rp, True) - C.pi_c(rm, True)) / (2 * dB)
    fs = r0.data["static"]["forces"]
    Fw, Fb = fs["windings"]["w"]["F_N"][2], fs["magnetic_materials"]["ball"]["F_N"][2]
    I = [c["current_A"] for r in (rm, rp) for c in r.data["static"]["circuits"]]
    lagrange_term = 1.5 * abs(I[1] - I[0]) / (2 * dB) * G
    print("virtual work", F_vw, "J x B + Maxwell", Fw + Fb, "parts", Fw, Fb, "Lagrangian term", lagrange_term)
    assert abs(F_vw - (Fw + Fb)) < TOL_DEVICE * (abs(Fw) + abs(Fb))  # the total is a difference of the parts
    assert lagrange_term > 10 * TOL_DEVICE * (abs(Fw) + abs(Fb))


# ---------------------------------------------------------------- contacts
@pytest.mark.parametrize("cut,B0", [("across", 1.0), ("along", 1.0), ("along", 3.0)])
def test_split_sphere_contact_force(solve, cut, B0):
    """Half balls in contact, cut across (z = 0) or along (x = 0) a uniform field: -pi a^2 mu0 M^2 / 4 (attract)
    and +pi a^2 mu0 M^2 / 8 (repel; the gap traction mu0 H_t^2 / 2 is the contact part: 11 % of the force at 1 T,
    5.5 times it at 3 T, where the curved face pulls the other way); equal and opposite on the two halves; contact
    area pi a^2 (faceted); the two-sided H_t difference reported."""
    res = solve(f"3d_split_{cut}_0mm" + ("" if B0 == 1.0 else f"_{B0:g}T"))
    ref = C.ref_split(B0)["across_field" if cut == "across" else "along_field"]
    k = 2 if cut == "across" else 0
    h1, h2 = C.magnetic_force_3d(res, "h1"), C.magnetic_force_3d(res, "h2")
    F_ref = ref["closed_form_N"]
    print(cut, "h1", h1["F_N"], "h2", h2["F_N"], "closed form", F_ref, "method", h1.get("method"))
    scale = abs(ref["curved_face_N"]) + abs(ref["contact_face_N"])
    assert abs(h1["F_N"][k] - F_ref) < TOL_CONTACT * scale
    assert abs(-h2["F_N"][k] - F_ref) < TOL_CONTACT * scale
    assert "virtual gap" in h1["method"]
    c = h1["contact"]["h2"]
    assert c["area_m2"] == pytest.approx(math.pi * A * A, rel=2e-2)
    assert math.isfinite(c["Ht_jump_relative"]) and c["Ht_jump_relative"] >= 0
    assert abs(c["F_N"][k] - ref["contact_face_N"]) < TOL_CONTACT * scale


# ---------------------------------------------------------------- superconductor next to iron
def test_superconductor_next_to_iron(solve):
    """A superconducting sphere next to a saturating iron sphere at order 2, with the converged superconductor force: both forces against the axisymmetric
    reference (+2453 N, -2457 N) and their closure in the uniform field (main at order 2: +2415.8 and
    -2440.7 N, closure 1.0 %; at order 1 the closure was a cancellation of 8.5 % and 17 % errors)."""
    res = solve("3d_sc_next_to_iron")
    fs = C.sc_force_3d(res, "scball")[2]
    fi = C.magnetic_force_3d(res, "ball")["F_N"][2]
    print("superconductor", fs, "iron", fi)
    assert C.rel(fs, 2453.0) < 3e-2
    assert C.rel(fi, -2457.0) < 3e-2
    assert abs(fs + fi) < 2e-2 * abs(fi)
