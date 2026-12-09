"""Clusters of touching bodies (docs/physics/forces.md, "Clusters of touching bodies"; docs/design_format.md,
"Energies and forces with magnetic materials").

Bodies that touch one another (superconducting and magnetic, in any mix) form a cluster, `forces.clusters`. The cluster
touches no other source of stress, so the volume form around it gives its total. Each body keeps the surface form with
the contact tractions, which are opposite on the two sides of each contact, so the bodies' forces add up to the surface
form around the cluster; their sum less the total is the residual, the error estimate of the split, and above 1 % of
the cluster's largest force the coded warning `forces.contact_split` says so.

References:
* A superconducting core in a saturable iron shell in a gradient: the cluster's outer surface is a smooth sphere (no
  contact line), so the residual is the surface form's discretization error; the faces shared by core and shell carry
  equal and opposite stresses of a vanishing gap, mu0 |H_t|^2 / 2 (on the core) and its reaction (on the shell), and a
  wrong sign of either breaks the identity by twice the core's force.
* A superconducting disc flush on, and inset in, a knee-law cylinder in a solenoid: a contact line where
  superconductor, iron and vacuum meet. The cluster's total closes with the winding's J x B force; the per-body
  forces of resolved gaps (0.2 to 0.8 mm, the volume form of each body) are flush +297 N (disc) and -30 N (iron),
  inset about -195 N and +477.5 N, so the total at contact is near their sum, while the per-body surface forms at
  contact are far from them (flush: -89 N and +317 N at a 0.5 mm mesh): the warning must say so.
* Two magnetic bodies of different permeability in contact (a sphere cut by a 45-degree cone, the polar piece of the
  knee law, the rest linear mu_r 10): the contact part takes H_t from the side of lower secant permeability and
  reports the part with each side's H_t; the range of the three holds the extrapolation of resolved gaps.
"""
from __future__ import annotations

import math
import os

import _forces_energy_cases as C
import axionmultiphysics as axmp
import pytest

mc = C._mc
SLOW = pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="slow (set AXMP_SLOW=1)")

_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("force_clusters")

    def run(name: str, d: dict, **kw):
        if name not in _SOLVED:
            _SOLVED[name] = axmp.Design(d).solve(str(root / name), verbose=0, **kw)
        return _SOLVED[name]

    return run


# Tolerances: ten times the value measured with the implementation (lr8), under the ceiling in brackets.
TOL_RESIDUAL_SMOOTH = 5e-3  # the core-in-shell cluster: |residual| / largest force; measured 3.7e-4 (1 T) and 1.0e-4
#                             (3 T) at h = 5 mm, 4.4e-4 and 1.5e-4 at 2.5 mm [1e-2]
TOL_DISC_CLOSURE = 5e-4     # the disc clusters: |total + winding| / |winding|; measured 2e-5 (flush) and 5e-5 (inset)
#                             [1e-2]
TOL_DISC_REF = 3e-2         # the disc clusters' total against the resolved-gap per-body sum: measured 1.6 % (flush;
#                             the 0.4 mm gap itself changes the winding's force by 1.2 %) and 0.2 % (inset) [3e-2]
TOL_SAME = 1e-12            # a contact part against the one-sided value it equals, and the two sides of a contact
#                             (the same numbers: round-off)
TOL_RESIDUAL_3D = 3.5e-2    # the core-in-shell cluster in 3D: |residual_z| / largest force; measured 3.5e-3 (the
#                             bodies' surface forms; across, 17 %: a small difference of large pressures) [5e-2]
TOL_CLUSTER_3D = 5e-3      # the 3D core-in-shell cluster's total against the axisymmetric one: measured 1.3e-4 [1e-2]
AXI_CORE_SHELL_3T = 402.78  # the axisymmetric total of the core in the shell at 3 T (402.779 N at 2.5 mm, 402.752 N
#                             at 5 mm)
TOL_GAP_SWEEP = 3e-2        # the dissimilar contact against the extrapolations of resolved gaps: measured 0.73 %
#                             (linear through the two smallest gaps) and 1.2 % (Aitken) at 1 T [3e-2]


def core_shell(B0: float, h: float, mech: bool = False) -> dict:
    """A superconducting sphere (r 0.05 m) inside a knee-law iron shell (to r 0.08 m) in B0 + G z (G = 0.5 T/m)."""
    regs = [{"name": "shell", "shape": mc.full_disk(0.0, 0.08), "material": "fe", "mesh_size": h, "surface_size": h},
            {"name": "core", "shape": mc.full_disk(0.0, 0.05), "material": "nb", "mesh_size": h, "surface_size": h}]
    mats = {"fe": dict(mc.KNEE)}
    extra = {}
    if mech:
        mats["fe"]["mechanical"] = dict(mc.MECH_IRON)
        mats["nbm"] = {"kind": "superconductor", "mechanical": dict(mc.MECH_IRON)}
        regs[1]["material"] = "nbm"
        extra["mechanics"] = {"supports": [], "cooldown": False}
    return mc.axi("core_shell", mats, regs, h, mc.expand_gradient(mc.gradient_grid(B0, mc.G)), **extra)


def disc_on_iron(r_disc: float, h: float, gap: float = 0.0, disc_mech: bool = False) -> dict:
    """A superconducting disc (10 mm thick) on a knee-law cylinder (r 30 mm, 40 mm long) inside a solenoid of 5e4
    ampere-turns: flush (r_disc = 30 mm) or inset (20 mm); `gap` lifts the disc; `disc_mech` makes the disc alone
    structural."""
    def rect(n, mat, r, z, hh):
        return {"name": n, "material": mat, "shape": {"rect": {"r": list(r), "z": list(z)}}, "mesh_size": 2 * hh,
                "surface_size": hh}
    regs = [rect("lower", "fe", (0.0, 0.03), (-0.04, 0.0), h),
            rect("disc", "nbm" if disc_mech else "nb", (0.0, r_disc), (gap, 0.01 + gap), h),
            rect("coil", "pack", (0.045, 0.06), (-0.05, 0.05), 8 * h)]
    d = {"schema": "axionmultiphysics.design/1", "name": "disc_on_iron",
         "description": "superconducting disc on an iron cylinder in a solenoid",
         "materials": {"fe": dict(mc.KNEE), "pack": {"kind": "vacuum"}}, "regions": regs,
         "mesh": {"order": 2, "size": 0.05, "surface_size": 4 * h, "domain_radius": 0.4},
         "windings": [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 5.0e4}]}
    if disc_mech:
        d["materials"]["nbm"] = {"kind": "superconductor", "mechanical": dict(mc.MECH_IRON)}
        d["mechanics"] = {"supports": [{"region": "disc", "fix": "z"}], "cooldown": False}
    return d


def cone_dissimilar(B0: float, gap: float, h: float = 0.005) -> dict:
    """A sphere (a = 0.1 m) cut by the cone theta = 45 degrees: the polar piece of the knee law, the rest linear
    mu_r 10, in a uniform field; with gap > 0 the polar piece is lifted by `gap` along z (a resolved gap)."""
    a, b = mc.A, math.pi / 4
    polar = {"contour": {"start": [0.0, gap], "segments": [
        {"line": [a * math.sin(b), a * math.cos(b) + gap]},
        {"ellipse": {"center": [0.0, gap], "axes": [a, a], "t": [math.pi / 2 - b, math.pi / 2]}},
        {"line": [0.0, gap]}]}}
    rest = {"contour": {"start": [0.0, -a], "segments": [
        {"ellipse": {"center": [0.0, 0.0], "axes": [a, a], "t": [-math.pi / 2, math.pi / 2 - b]}},
        {"line": [0.0, 0.0]},
        {"line": [0.0, -a]}]}}
    hh = h if gap == 0 else min(h, gap)
    regs = [{"name": "polar", "shape": polar, "material": "pm", "mesh_size": 0.01, "surface_size": hh},
            {"name": "rest", "shape": rest, "material": "rm", "mesh_size": 0.01, "surface_size": hh}]
    return mc.axi("cone_dissimilar", {"pm": dict(mc.KNEE), "rm": dict(mc.LIN10)}, regs, hh,
                  {"type": "uniform", "Bz": B0})


def cluster_of(res, body: str) -> dict:
    for c in res.data["forces"].get("clusters", []):
        if body in c["bodies"]:
            return c
    raise KeyError(body)


def finding_codes(res) -> list:
    return [f.get("code") for f in res.data.get("findings", [])]


# ------------------------------------------------------------------------------------- a core in a shell (smooth)
@pytest.mark.parametrize("B0", [1.0, 3.0])
def test_core_in_shell_bodies_add_up_to_the_cluster_total(solve, B0):
    """The superconducting core and the iron shell touch over a whole sphere and the cluster's surface is the smooth
    outer sphere: the bodies' forces (surface forms, the shell's inner face and the core's face loaded by the stress
    of a vanishing gap, equal and opposite) add up to the cluster's volume form to the surface form's discretization
    error; a wrong sign on either side of the shared face breaks it by twice the core's force."""
    res = solve(f"core_shell_{B0:g}", core_shell(B0, 0.005))
    f = res.data["forces"]
    c = cluster_of(res, "superconductor:core")
    assert sorted(c["bodies"]) == ["iron:shell", "superconductor:core"]
    assert sorted(c["regions"]) == ["core", "shell"]
    assert c["method"].startswith("volume")
    core, shell = f["superconductor:core"]["Fz_N"], f["iron:shell"]["Fz_N"]
    big = max(abs(core), abs(shell), abs(c["Fz_N"]))
    print("core", core, "shell", shell, "total", c["Fz_N"], "sum", c["bodies_Fz_sum_N"], "residual",
          c["residual_Fz_N"], c["residual_relative"])
    assert c["bodies_Fz_sum_N"] == pytest.approx(core + shell, rel=1e-12, abs=1e-12 * big)
    assert c["residual_Fz_N"] == pytest.approx(c["bodies_Fz_sum_N"] - c["Fz_N"], rel=1e-12, abs=1e-12 * big)
    assert abs(c["residual_Fz_N"]) < TOL_RESIDUAL_SMOOTH * big
    assert abs(core) > 20 * TOL_RESIDUAL_SMOOTH * big  # the shared face's stress is large enough to test its sign
    # a superconductor touching magnetic material: warned about whatever the residual (here 4e-4)
    assert "forces.contact_split" in finding_codes(res)


# ------------------------------------------------------------------------------------- a disc on iron (contact line)
@pytest.mark.parametrize("kind,r_disc,ref_disc,ref_iron", [("flush", 0.03, 297.0, -30.0),
                                                           ("inset", 0.02, -195.0, 477.5)])
def test_disc_on_iron_cluster_total(solve, kind, r_disc, ref_disc, ref_iron):
    """The disc and the iron touch along a contact line. The cluster's total (the volume form around both) closes with
    the winding's J x B force and agrees with the resolved-gap per-body forces' sum; the bodies' own forces (surface
    forms with the stress of a vanishing gap on the shared faces) are not the closing-gap forces, and the coded warning
    `forces.contact_split` reports the residual of their sum."""
    res = solve(f"disc_{kind}", disc_on_iron(r_disc, 0.0005))
    f = res.data["forces"]
    c = cluster_of(res, "superconductor:disc")
    assert sorted(c["bodies"]) == ["iron:lower", "superconductor:disc"]
    total, w = c["Fz_N"], f["w"]["Fz_N"]
    print(kind, "disc", f["superconductor:disc"]["Fz_N"], "iron", f["iron:lower"]["Fz_N"], "total", total, "winding", w,
          "residual", c["residual_Fz_N"], c["residual_relative"], "layer elements", c["layer_min_elements"])
    assert abs(total + w) < TOL_DISC_CLOSURE * abs(w)
    assert abs(total - (ref_disc + ref_iron)) < TOL_DISC_REF * abs(ref_disc + ref_iron)
    # the residual understates the split's error here (the two bodies' errors are opposite: flush, -82 and +352 N at
    # this mesh against +297 and -30 N); a cluster with a superconductor is warned about whatever the residual
    assert abs(c["residual_Fz_N"]) > 0
    assert "forces.contact_split" in finding_codes(res)
    assert any(x.startswith("forces.contact_split") for x in res.data["warnings"])


# ------------------------------------------------------------------------------------- dissimilar magnetic contact
def test_dissimilar_contact_takes_Ht_from_the_lower_permeability_side(solve):
    """Below the knee the polar piece (mu_r 1000) is the more permeable side and the rest (mu_r 10) the less: both
    bodies' contact parts are the parts with the rest's H_t, and the two sides' parts bracket them."""
    res = solve("cone_dissimilar_0.3", cone_dissimilar(0.3, 0.0))
    polar = C.magnetic_force_2d(res, "polar")["contact"]["rest"]
    rest = C.magnetic_force_2d(res, "rest")["contact"]["polar"]
    print("polar", polar, "rest", rest)
    assert polar["Fz_N"] == pytest.approx(polar["Fz_Ht_neighbour_N"], rel=TOL_SAME)
    assert rest["Fz_N"] == pytest.approx(rest["Fz_Ht_body_N"], rel=TOL_SAME)
    assert polar["Fz_N"] == pytest.approx(-rest["Fz_N"], rel=TOL_SAME)


def aitken(F):
    """Aitken's extrapolation of three values at halving gaps."""
    d1, d2 = F[1] - F[0], F[2] - F[1]
    return F[2] - d2 * d2 / (d2 - d1)


@SLOW
def test_dissimilar_contact_against_resolved_gaps(solve):
    """At 1 T the polar piece's contact force against resolved gaps of 0.5, 0.25 and 0.125 mm (each body's volume form,
    extrapolated to contact linearly through the two smallest gaps and by Aitken's method). There the saturated polar
    piece is the less permeable side, whose H_t the reported force takes: 7714 N against 7771 N (linear) and 7806 N
    (Aitken); with the rest's H_t it would be 7802 N. The extrapolations lie in the range of the reported and the two
    one-sided values, widened by their own spread (35 N): that range is the error bar. (This case does not
    discriminate between the sides; a plunger in a sleeve does, docs/physics/forces.md.)"""
    gaps = (0.0005, 0.00025, 0.000125)
    F = [C.magnetic_force_2d(solve(f"cone_dissimilar_1_{g * 1e3:g}mm", cone_dissimilar(1.0, g)), "polar")["Fz_N"]
         for g in gaps]
    lin, ait = 2 * F[2] - F[1], aitken(F)
    res = solve("cone_dissimilar_1", cone_dissimilar(1.0, 0.0))
    fp = C.magnetic_force_2d(res, "polar")
    part = fp["contact"]["rest"]
    candidates = [fp["Fz_N"]] + [fp["Fz_N"] - part["Fz_N"] + part[k] for k in ("Fz_Ht_body_N", "Fz_Ht_neighbour_N")]
    lo, hi = min(candidates), max(candidates)  # the range of the reported and the two one-sided values
    spread = abs(ait - lin)
    print("sweep", F, "linear", lin, "aitken", ait, "reported", fp["Fz_N"], "range", lo, hi)
    for ref in (lin, ait):
        assert abs(fp["Fz_N"] - ref) < TOL_GAP_SWEEP * abs(ref)
        assert lo - spread <= ref <= hi + spread


@SLOW
@pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")
def test_core_in_shell_cluster_3d(solve):
    """The core in the shell in 3D (order 2, B0 = 3 T in the gradient): the cluster's bodies, total and residual."""
    regs = [{"name": "shell", "solid": mc.sph([0, 0, 0], 0.08), "material": "fe"},
            {"name": "core", "solid": mc.sph([0, 0, 0], 0.05), "material": "nb"}]
    d = C.design("3d_ball_knee_1_coarse", 3.0)
    d["name"], d["materials"], d["regions"] = "core_shell3d", {"fe": dict(mc.KNEE)}, regs
    d["mesh"]["surface_size"] = 0.02
    res = solve("core_shell3d", d)
    st = res.data["static"]["forces"]
    (c,) = st["clusters"]
    assert sorted(c["bodies"]) == ["core", "shell"] and sorted(c["regions"]) == ["core", "shell"]
    core, shell = st["superconductors"]["core"]["F_N"], st["magnetic_materials"]["shell"]["F_N"]
    big = max(abs(core[2]), abs(shell[2]), abs(c["F_N"][2]))
    print("core", core, "shell", shell, "cluster", c)
    for k in range(3):
        assert c["bodies_F_sum_N"][k] == pytest.approx(core[k] + shell[k], rel=1e-12, abs=1e-12 * big)
    assert abs(c["residual_F_N"][2]) < TOL_RESIDUAL_3D * big
    assert abs(core[2]) > 10 * TOL_RESIDUAL_3D * big
    # the total against the axisymmetric engine's (402.78 N at 2.5 mm, 402.75 N at 5 mm; measured 402.83 N, 1.3e-4)
    # and its transverse part (measured 0.9 % of F_z; the bodies' sum leaves 54 %)
    assert c["F_N"][2] == pytest.approx(AXI_CORE_SHELL_3T, rel=TOL_CLUSTER_3D)
    assert math.hypot(c["F_N"][0], c["F_N"][1]) < 2e-2 * abs(c["F_N"][2])


# ------------------------------------------------------------------------------------- contacts and layers
def test_same_material_contact_balances_exactly(solve):
    """Two parts of one material in contact with a tangential field on the contact (the sphere cut by the 45-degree
    cone, below the knee): at equal permeability both sides take the mean of the two H_t, so the contact parts on the
    two bodies are equal and opposite to round-off; each side's own H_t would leave a difference of the size of the
    H_t jump (here 9.3e-10 of the part: below the knee H_t is small and the part is mostly B_n^2 / (2 mu0))."""
    res = solve("cone_0.3", C.design("axi_cone_0.3"))  # below the knee: one secant permeability on both sides
    po = C.magnetic_force_2d(res, "polar")["contact"]["rest"]
    re_ = C.magnetic_force_2d(res, "rest")["contact"]["polar"]
    print("polar", po, "rest", re_)
    assert po["Fz_N"] == pytest.approx(-re_["Fz_N"], rel=TOL_SAME)
    assert abs(po["Fz_Ht_body_N"] - po["Fz_Ht_neighbour_N"]) > 1e2 * TOL_SAME * abs(po["Fz_N"])  # a real jump


def test_squeezed_layer_is_reported(solve):
    """A ring core with its winding wound close around it: the core's layer is squeezed by the winding below two element
    heights (0.9), which `forces.layer_squeezed` reports with the thinnest layer, as `layer_min_elements` does in the
    core's force; next to iron or a winding this is a finding of kind info (it cost about 1e-4 of the force in the
    tests), not a warning."""
    res = solve("toroid", C.design("axi_toroid_50000"))
    core = res.data["forces"]["iron:core"]
    (f,) = [x for x in res.data["findings"] if x["code"] == "forces.layer_squeezed"]
    print(core, f)
    assert core["method"].startswith("volume") and core["layer_min_elements"] < 2
    assert f["kind"] == "info" and f["details"]["body"] == "iron:core" and f["details"]["superconductor"] is False
    assert f["details"]["layer_min_elements"] == pytest.approx(core["layer_min_elements"], rel=1e-12)
    assert not any(w.startswith("forces.layer_squeezed") for w in res.data["warnings"])


def test_layer_squeezed_next_to_a_superconductor_warns(solve):
    """A superconducting disc 0.4 mm above the iron at a 0.5 mm mesh: the disc's layer is squeezed below one element
    height, where the force's error reached 14 to 17 % (the closure with the winding); that is a warning."""
    res = solve("disc_gap", disc_on_iron(0.03, 0.0005, gap=0.0004))
    disc = res.data["forces"]["superconductor:disc"]
    found = [x for x in res.data["findings"] if x["code"] == "forces.layer_squeezed"]
    print(disc.get("layer_min_elements"), found)
    (f,) = [x for x in found if x["details"]["body"] == "superconductor:disc"]
    assert f["kind"] == "warning" and f["details"]["superconductor"] is True
    assert f["details"]["layer_min_elements"] < 1
    assert any(w.startswith("forces.layer_squeezed") and "superconductor:disc" in w for w in res.data["warnings"])


def test_partly_structural_cluster_is_warned(solve):
    """The flush disc on the iron with only the disc structural: the disc's applied magnetic load is its part of the
    surface split (its reported force, about -82 N at this mesh), not the closing-gap force (about +297 N); the
    mechanics says so with a coded warning, and does not correct the net load to the cluster's total."""
    res = solve("disc_flush_mech", disc_on_iron(0.03, 0.0005, disc_mech=True))
    f = res.data["forces"]
    ch = res.data["mechanics"]["checks"]
    (p,) = ch["magnetic_pressure_net_load"]
    print("disc", f["superconductor:disc"]["Fz_N"], "pressure", p, "net", ch.get("magnetic_net_load"))
    assert p["applied_Fz_N"] == pytest.approx(f["superconductor:disc"]["Fz_N"], rel=1e-9)
    assert "magnetic_net_load" not in ch
    (w,) = [x for x in res.data["findings"] if x["code"] == "mechanics.cluster_partly_structural"]
    assert w["kind"] == "warning" and w["details"]["structural"] == ["superconductor:disc"]
    assert any(x.startswith("mechanics.cluster_partly_structural") for x in res.data["warnings"])
