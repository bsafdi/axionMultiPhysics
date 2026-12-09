"""General background fields in the axisymmetric engine and against the 3D engine (tests T3, T4).

The 2D engine admits backgrounds axisymmetric about the z axis (a coaxial loop, an axial dipole, sums of such, a grid
shifted along z) through the meridional queries of the kind. References: the multipole solution of a sphere in an
axial field (tests/reference/background_sources_reference.py: sphere_in_axial_field, degree l scaled by
(2l+1) mu_r/(l mu_r + l + 1) inside), and the other engine. Order 2 elements.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import axionmultiphysics as axmp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "g0"))
sys.path.insert(0, str(ROOT / "benchmarks"))
import _general_background_cases as C  # noqa: E402

ref = C.ref
SLOW = bool(os.environ.get("AXMP_SLOW"))
MPI = bool(os.environ.get("AXMP_MPI"))
HAVE_3D = axmp.build_info()["engine_3d"]
MU0 = ref.MU0

R_SPHERE = 0.06
LOOP_AX = {"type": "loop", "center": [0.0, 0.0, 0.16], "axis": [0.0, 0.0, 1.0], "radius": 0.12,
           "ampere_turns": 4.0e4}
# outside the domain sphere (radius 0.3 m; a point dipole inside the meshed domain is refused,
# background.dipole_in_domain), its moment raised so that its field at the sphere is of the earlier design's order
DIPOLE_AX = {"type": "dipole", "center": [0.0, 0.0, -0.36], "moment_A_m2": [0.0, 0.0, 5530.0]}
# ceilings, of the largest |B| sampled: measured on main with the same loop's field given as a legacy (r, z) grid
# (h = 2.5 mm, the wire outside it): 2D against the series 3.7e-3 (mu_r 10) and 9.2e-4 (superconductor); 3D 3.8e-3
# and 5.0e-3; 3D against 2D 5.0e-3 and 5.2e-3 (67 863 elements). The two engines' Psi for the coaxial port pickup agree
# to 1e-4 with a uniform background (tests/test_background_3d.py); 2e-3 here (a loop source next to the domain)
B_2D, B_3D, PSI_2D3D = 2e-2, 3e-2, 2e-3


def coefficients(bg: dict) -> np.ndarray:
    if bg["type"] == "loop":
        return ref.applied_coefficients_loop(bg["ampere_turns"], bg["radius"], bg["center"][2], 60)
    return ref.applied_coefficients_dipole(bg["moment_A_m2"][2], bg["center"][2], 60)


def sphere2d(bg: dict, material: str) -> dict:
    d = {"schema": "axionmultiphysics.design/1", "name": f"t4_2d_{bg['type']}_{material}",
         "regions": [{"name": "ball", "shape": {"disk": {"center": [0.0, 0.0], "radius": R_SPHERE}},
                      "material": material}],
         "mesh": {"order": 2, "size": 0.01, "surface_size": 0.002, "domain_radius": 0.3},
         "background": copy.deepcopy(bg)}
    if material == "mu10":
        d["materials"] = {"mu10": {"kind": "linear", "mu_r": 10.0}}
    else:
        d["superconductors"] = [{"body": "ball"}]
    return d


def sphere3d(bg: dict, material: str) -> dict:
    d = {"schema": "axionmultiphysics.design/1", "name": f"t4_3d_{bg['type']}_{material}", "symmetry": "3d",
         "regions": [{"name": "ball", "solid": {"sphere": {"center": [0.0, 0.0, 0.0], "radius": R_SPHERE}},
                      "material": material}],
         "mesh": {"order": 2, "size": 0.03, "surface_size": 0.006, "domain_radius": 0.3},
         "background": copy.deepcopy(bg)}
    if material == "mu10":
        d["materials"] = {"mu10": {"kind": "linear", "mu_r": 10.0}}
    return d


PROBES_RZ = [(0.02, 0.01), (0.03, -0.03), (0.0, 0.035),                     # inside
             (0.075, 0.0), (0.05, 0.05), (0.0, -0.08), (0.1, 0.03), (0.04, -0.09)]  # outside
SURFACE_RZ = [(R_SPHERE * 1.03 * math.sin(t), R_SPHERE * 1.03 * math.cos(t)) for t in (0.4, 1.2, 1.9, 2.7)]


_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("bg_general_axi")

    def run(doc, ranks=1):
        key = (json.dumps(doc, sort_keys=True), ranks)
        if key not in _SOLVED:
            _SOLVED[key] = axmp.Design(copy.deepcopy(doc)).solve(root / f"{doc['name']}_{len(_SOLVED)}", verbose=0,
                                                                 mpi_ranks=ranks)
        return _SOLVED[key]

    return run


def sample2d(res, rz) -> np.ndarray:
    s = res.sample([p[0] for p in rz], [p[1] for p in rz])
    return np.array([s["Br"], np.zeros(len(rz)), s["Bz"]]).T   # (B_x, B_y, B_z) on the plane y = 0


def sample3d(res, rz, phi: float = 0.7) -> np.ndarray:
    xs = [p[0] * math.cos(phi) for p in rz]
    ys = [p[0] * math.sin(phi) for p in rz]
    s = res.sample(xs, ys, [p[1] for p in rz])
    B = np.array([s["Bx"], s["By"], s["Bz"]]).T
    c, sn = math.cos(phi), math.sin(phi)
    return np.stack([B[:, 0] * c + B[:, 1] * sn, -B[:, 0] * sn + B[:, 1] * c, B[:, 2]], -1)  # (B_r, B_phi, B_z)


@pytest.mark.parametrize("bg", [LOOP_AX, DIPOLE_AX], ids=["loop", "dipole"])
@pytest.mark.parametrize("material", ["mu10", "superconductor"])
def test_sphere_in_an_axial_source_2d(solve, bg, material):
    """T4, 2D: fields inside and outside the sphere and its surface field against the multipole series."""
    r = solve(sphere2d(bg, material))
    pts = PROBES_RZ + SURFACE_RZ
    want = ref.sphere_in_axial_field(R_SPHERE, 10.0 if material == "mu10" else 0.0, coefficients(bg),
                                     [[p[0], 0.0, p[1]] for p in pts])
    got = sample2d(r, pts)
    scale = np.max(np.linalg.norm(want, axis=1))
    err = np.max(np.linalg.norm(got - want, axis=1)) / scale
    print("2D", bg["type"], material, "max error / max|B|", err)
    assert err <= B_2D


@pytest.mark.skipif(not (HAVE_3D and SLOW), reason="3D solves: an MPI build and AXMP_SLOW=1")
@pytest.mark.parametrize("bg", [LOOP_AX, DIPOLE_AX], ids=["loop", "dipole"])
@pytest.mark.parametrize("material", ["mu10", "superconductor"])
def test_sphere_in_an_axial_source_3d_against_2d(solve, bg, material):
    """T4: the 3D engine on the same physics: against the series and against the 2D engine (no B_phi)."""
    r3 = solve(sphere3d(bg, material), ranks=4 if MPI else 1)
    r2 = solve(sphere2d(bg, material))
    pts = PROBES_RZ + SURFACE_RZ
    want = ref.sphere_in_axial_field(R_SPHERE, 10.0 if material == "mu10" else 0.0, coefficients(bg),
                                     [[p[0], 0.0, p[1]] for p in pts])
    g3 = sample3d(r3, pts)
    g2 = sample2d(r2, pts)
    scale = np.max(np.linalg.norm(want, axis=1))
    e3 = np.max(np.linalg.norm(g3 - want, axis=1)) / scale
    e32 = np.max(np.linalg.norm(g3 - g2, axis=1)) / scale
    print("3D", bg["type"], material, "vs series", e3, "vs 2D", e32)
    assert e3 <= B_3D and e32 <= B_3D
    assert np.max(np.abs(g3[:, 1])) <= B_3D * scale     # no azimuthal field


def coax_design(bg: dict, axisymmetric: bool) -> dict:
    import fullwave3d_background as fb
    d = fb.design(False, bg, fb.R1, (0.02,), axisymmetric=axisymmetric,
                  mesh={"order": 2, "size": 0.15, "surface_size": 0.05})
    d.pop("fullwave")
    return d


COAX_LOOP = {"type": "loop", "center": [0.0, 0.0, 0.55], "axis": [0.0, 0.0, 1.0], "radius": 0.6,
             "ampere_turns": 2.0e5}


def test_coaxial_loop_psi_2d(solve):
    """T4, 2D Psi with a coaxial loop: the engine's form is unchanged (5.5: the pickup field is confined, every M_lm
    vanishes); the loop's field equals the same field given as an (r, z) grid (the default path) to the grid's
    interpolation error (h = 5 mm on a smooth field: 1e-5)."""
    import _coil_field
    r_loop = solve(coax_design(COAX_LOOP, True))
    rn = np.round(np.arange(0.0, 0.5001, 0.005), 12)
    zn = np.round(np.arange(-0.5, 0.5001, 0.005), 12)
    R, Z = np.meshgrid(rn, zn)
    Br, Bz = _coil_field.loop_field(0.6, 0.55, 2.0e5, R.ravel(), Z.ravel())
    grid = {"type": "grid", "r": rn.tolist(), "z": zn.tolist(), "Br": (Br * MU0 / _coil_field.MU0).tolist(),
            "Bz_grid": (Bz * MU0 / _coil_field.MU0).tolist()}
    r_grid = solve(coax_design(grid, True))
    p1, p2 = r_loop.coupling["Psi_SI_H_T_m2"], r_grid.coupling["Psi_SI_H_T_m2"]
    print("2D Psi loop", p1, "grid", p2)
    assert p1 == pytest.approx(p2, rel=1e-4)


@pytest.mark.skipif(not (HAVE_3D and SLOW), reason="3D solves: an MPI build and AXMP_SLOW=1")
def test_coaxial_loop_psi_3d_against_2d(solve):
    """T4: Psi of the coaxial port pickup in the coaxial loop's field, 3D against 2D (no exterior term: the loop's
    axis passes through the domain centre)."""
    p3 = solve(coax_design(COAX_LOOP, False), ranks=4 if MPI else 1).coupling["Psi_SI_H_T_m2"]
    p2 = solve(coax_design(COAX_LOOP, True)).coupling["Psi_SI_H_T_m2"]
    print("Psi 3D", p3, "2D", p2)
    assert p3 == pytest.approx(p2, rel=PSI_2D3D)


# ======================================================================================== T3 in 2D
def _comparable(res) -> dict:
    import g0
    doc = copy.deepcopy(res.data)
    for k in ("design", "input", "name", "source"):
        doc.pop(k, None)
    return {p: v for p, v in g0.leaves(doc) if not (g0.maskable(p) or p.endswith("/file") or "/mesh/info/" in p)}


@pytest.mark.parametrize("variant", [
    {"type": "uniform", "B": [0.0, 0.0, 0.2]},
    {"type": "uniform", "Bz": 0.2, "center": [0.0, 0.0, -0.3], "psi": True},
])
def test_default_path_spellings_give_byte_equal_results_2d(variant, tmp_path):
    """T3 in 2D: a canonical spelling runs the legacy code (all results equal, bits). Both solves run on one OpenMP
    thread: on several the axisymmetric engine's reductions are not bitwise reproducible (measured: the same document
    solved twice on 4 threads differs in 338 leaves, on 1 thread in none); the count is set in a worker thread, since
    OpenMP keeps it per OS thread."""
    from concurrent.futures import ThreadPoolExecutor

    def one_thread(doc, wd):
        def run():
            axmp.set_threads(1)
            return axmp.Design(copy.deepcopy(doc)).solve(wd, verbose=0)
        with ThreadPoolExecutor(1) as ex:
            return ex.submit(run).result()

    base = sphere2d({"type": "uniform", "Bz": 0.2}, "superconductor")
    alt = copy.deepcopy(base)
    alt["background"] = variant
    ca, cb = _comparable(one_thread(base, tmp_path / "legacy")), _comparable(one_thread(alt, tmp_path / "canonical"))
    assert set(ca) == set(cb)
    assert not [p for p in ca if ca[p] != cb[p]]


def test_2d_sum_of_admissible_kinds(solve):
    """A sum of a coaxial loop and an axial dipole in 2D: the field is the superposition (each design linear)."""
    s = {"type": "sum", "terms": [copy.deepcopy(LOOP_AX), copy.deepcopy(DIPOLE_AX)]}
    rs = solve(sphere2d(s, "mu10"))
    ra, rb = solve(sphere2d(LOOP_AX, "mu10")), solve(sphere2d(DIPOLE_AX, "mu10"))
    pts = PROBES_RZ
    Bs, Ba, Bb = sample2d(rs, pts), sample2d(ra, pts), sample2d(rb, pts)
    assert np.max(np.linalg.norm(Bs - Ba - Bb, axis=1)) <= 1e-9 * np.max(np.linalg.norm(Bs, axis=1))


def test_dipole_inside_an_automatic_domain_is_refused_before_the_solve(tmp_path):
    """Without mesh.domain_radius the domain is the mesher's, so validate cannot decide: the dipole inside it is
    refused before the solve (background.dipole_in_domain)."""
    d = {"schema": "axionmultiphysics.design/1", "name": "dipole_auto_domain",
         "regions": [{"name": "ring", "shape": {"rect": {"r": [0.2, 0.25], "z": [-0.05, 0.05]}},
                      "material": "superconductor"}],
         "superconductors": [{"body": "ring"}],
         "background": {"type": "dipole", "center": [0.0, 0.0, 0.3], "moment_A_m2": [0.0, 0.0, 40.0]}}
    assert axmp.Design(copy.deepcopy(d)).validate()["ok"] is True
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(d).solve(tmp_path / "auto", verbose=0)
    assert e.value.code == "background.dipole_in_domain", (e.value.code, str(e.value))


def test_2d_grid_edge_in_a_sum_reports_the_grid_terms_jump(solve):
    """The grid-edge finding of a linear magnetic region across the cut of a grid term (2D): the tangential field at the
    cut is the grid term's own jump, also in a sum with a uniform term (which is continuous there). A mu_r = 10 slab
    across the edge r = 0.6 m of the coil grid; the sum's uniform term cancels the grid's B_z at the edge, or adds 5 T:
    measured before the fix 0.00025 and 5.14 T against 0.14164 T."""
    import _coil_field  # noqa: F401  (the grid's own helper module, imported by the cases)
    g = C.coil_rz_grid()
    rn, zn = np.asarray(g["r"]), np.asarray(g["z"])
    bz_edge = float(np.asarray(g["Bz_grid"]).reshape(len(zn), len(rn))[len(zn) // 2, -1])

    def design(bg, name):
        return {"schema": "axionmultiphysics.design/1", "name": name,
                "regions": [{"name": "slab", "shape": {"rect": {"r": [0.5, 0.7], "z": [-0.05, 0.05]}}, "material": "mu10"}],
                "materials": {"mu10": {"kind": "linear", "mu_r": 10.0}},
                "mesh": {"order": 2, "size": 0.05, "surface_size": 0.01, "domain_radius": 1.5}, "background": bg}

    def tangential(res):
        f = [x for x in res.data.get("findings", []) if x.get("code") == "background.grid_edge_in_magnetic_region"]
        assert f, res.data.get("findings")
        return {r["region"]: r["tangential_B_T"] for r in f[0]["details"]["regions"]}["slab"]

    alone = tangential(solve(design(g, "edge_grid")))
    for name, u in (("cancel", -bz_edge), ("add", 5.0)):
        s = {"type": "sum", "terms": [copy.deepcopy(g), {"type": "uniform", "Bz": u}]}
        got = tangential(solve(design(s, f"edge_sum_{name}")))
        print("2D grid edge: grid alone", alone, "in a sum", name, got)
        assert got == pytest.approx(alone, rel=1e-12)


@pytest.mark.skipif(not (HAVE_3D and SLOW), reason="3D solves: an MPI build and AXMP_SLOW=1")
def test_psi_false_term_2d_against_3d(solve):
    """A term with "psi": false in the axisymmetric engine: the coaxial port pickup in a sum of the coaxial loop and
    a uniform field along z kept out of Psi (its reaction stays in). The 3D engine's exclusion is the reference (its
    own test T11); the 2D Psi must equal the 3D one to PSI_2D3D, and the excluded part must be a sizeable share of
    the flux (the strength rule: at least 30 PSI_2D3D)."""
    excluded = {"type": "uniform", "Bz": 0.1, "psi": False}
    s = {"type": "sum", "terms": [copy.deepcopy(COAX_LOOP), excluded]}
    p3 = solve(coax_design(s, False), ranks=4 if MPI else 1).coupling["Psi_SI_H_T_m2"]
    p2 = solve(coax_design(s, True)).coupling["Psi_SI_H_T_m2"]
    s_in = {"type": "sum", "terms": [copy.deepcopy(COAX_LOOP), dict(excluded, psi=True)]}
    p2_in = solve(coax_design(s_in, True)).coupling["Psi_SI_H_T_m2"]
    print("psi false: Psi 3D", p3, "2D", p2, "2D with the term in Psi", p2_in)
    assert abs(p2_in - p2) >= 30 * PSI_2D3D * abs(p2), (p2_in, p2)
    assert p2 == pytest.approx(p3, rel=PSI_2D3D)


def test_2d_source_in_material_is_refused(tmp_path):
    """A coaxial loop whose wire runs through a magnetic sphere (2D): background.source_in_material before the solve,
    naming the region."""
    bg = {"type": "loop", "center": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "radius": 0.05, "ampere_turns": 1.0e3}
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(sphere2d(bg, "mu10")).solve(tmp_path / "wire_in_ball", verbose=0)
    assert e.value.code == "background.source_in_material", (e.value.code, str(e.value))
    assert e.value.details["region"] == "ball" and e.value.details["distance_m"] >= 0


def test_2d_source_near_material_at_the_threshold(tmp_path):
    """background.source_near_material (2D). The threshold of a magnetic region in the axisymmetric engine is 1.5 (the
    measured force on a sphere near a dipole stays within 4.8e-3 up to the refusal; docs/physics/general_backgrounds.md,
    "Sources near material"). With 6 mm elements on a mu_r 10 sphere: 0.016 m from the dipole the value is 1.62
    (measured) and the warning names the region with its value and threshold; 0.03 m away it is 0.87 and there is no
    warning. Both report the value and the threshold per region."""
    out = {}
    for gap in (0.016, 0.03):
        r = axmp.Design(C.near_design(gap, 0.006)).solve(tmp_path / f"near_{gap}", verbose=0)
        res = r.data["static"]["poloidal"]["background_source_resolution"]
        out[gap] = (res, C.near_findings(r))
        print("2D near material, gap", gap, res, [f.get("details") for f in out[gap][1]])
    (hi, f_hi), (lo, f_lo) = out[0.016], out[0.03]
    (r_hi,), (r_lo,) = hi["regions"], lo["regions"]
    assert r_hi["region"] == r_lo["region"] == "ball" and r_hi["threshold"] == r_lo["threshold"] == 1.5
    v_hi, v_lo = r_hi["value"], r_lo["value"]
    assert v_hi > 1.5 > v_lo > 0.5, (v_hi, v_lo)
    assert len(f_hi) == 1 and not f_lo, (f_hi, f_lo)
    (det,) = f_hi[0]["details"]["regions"]
    assert det["region"] == "ball" and det["threshold"] == 1.5 and det["value"] == pytest.approx(v_hi, rel=1e-12)


def test_2d_superconductor_resolution_from_its_surface_elements(tmp_path):
    """A superconductor sees the background through its surface only, so its value is taken over its surface elements.
    The sphere of radius 0.05 m with 2 mm surface elements (20 mm inside), a coaxial loop 0.025 m away: measured 0.122;
    the same sphere as mu_r 10, meshed at 20 mm throughout (surface_size does not refine it): 0.551, the value the
    superconductor's interior elements would give."""
    vals = {}
    for mat in ("superconductor", "mu10"):
        a, gap = 0.05, 0.025
        doc = {"schema": "axionmultiphysics.design/1", "name": f"surface_{mat}",
               "regions": [{"name": "ball", "shape": {"disk": {"center": [0.0, 0.0], "radius": a}}, "material": mat}],
               "mesh": {"order": 2, "size": 0.02, "surface_size": 0.002, "domain_radius": 0.3},
               "background": {"type": "loop", "center": [0.0, 0.0, math.sqrt((a + gap) ** 2 - a * a)],
                              "axis": [0.0, 0.0, 1.0], "radius": a, "ampere_turns": 2.0e4}}
        if mat == "mu10":
            doc["materials"] = {"mu10": {"kind": "linear", "mu_r": 10.0}}
        else:
            doc["superconductors"] = [{"body": "ball"}]
        r = axmp.Design(doc).solve(tmp_path / doc["name"], verbose=0)
        res = r.data["static"]["poloidal"]["background_source_resolution"]
        vals[mat] = {x["region"]: x["value"] for x in res["regions"]}["ball"]
        assert not C.near_findings(r)
    print("resolution: superconductor (surface elements)", vals["superconductor"], "mu_r 10 (all elements)", vals["mu10"])
    assert vals["superconductor"] < 0.2 and vals["mu10"] > 0.4, vals


@pytest.mark.parametrize("gap", [0.013, 0.008])
def test_wire_inside_the_force_layer_2d(solve, gap):
    """A loop's wire inside a superconductor's force layer (2D). The volume form needs div T = 0 wherever the layer
    function is not zero, and the wire is a current: the elements within one diameter of it are obstacles of the layer.
    A superconducting sphere (radius 0.05 m, 2 mm surface elements, layer 0.0173 m) and a coaxial loop (radius 0.05 m,
    2e4 A) whose wire passes 0.013 and 0.008 m from the surface (tests/_general_background_cases.py,
    wire_layer_design); the force against the multipole series (the Lorentz force of the sphere's reaction field on the
    wire, reference module: -510.47 and -767.92 N). Measured 4.7e-5 and 3.6e-5; without the obstacles +112 % and
    -165 %. Ceiling 1e-3, and the force must be the volume form."""
    r = solve(C.wire_layer_design(gap))
    f = r.data["forces"]["superconductor:ball"]
    want = C.wire_layer_force(gap)
    print("wire in the layer (2D), gap", gap, "Fz", f["Fz_N"], "series", want, "rel", f["Fz_N"] / want - 1,
          "method", f["method"], "layer", f.get("layer_thickness_m"))
    assert f["method"].startswith("volume"), f
    assert f["Fz_N"] == pytest.approx(want, rel=1e-3)


def test_wire_inside_a_superconductor_is_refused_2d(tmp_path):
    """A superconductor sees the background through its surface only, so its interior elements refuse only a source
    within one of their diameters: a wire that runs inside the body (a coaxial loop of radius 0.02 m at the centre of
    a superconducting sphere of radius 0.05 m, 0.03 m below its surface, away from the 2 mm surface elements) is still
    refused, and the refusal says that an interior element triggered it and that the region's mesh_size cures it when
    the source lies outside."""
    d = C.wire_layer_design(0.01)
    d["background"].update(center=[0.0, 0.0, 0.0], radius=0.02)
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(d).solve(tmp_path / "wire_inside", verbose=0)
    assert e.value.code == "background.source_in_material", (e.value.code, str(e.value))
    det = e.value.details
    assert det["region"] == "ball" and det["interior_element"] is True, det
    assert det["distance_m"] < det["element_size_m"], det
    assert "interior element" in str(e.value) and "mesh_size" in (e.value.hint or ""), (str(e.value), e.value.hint)


def sheet_design(kind: str, zc: float) -> dict:
    """A superconducting ring (r 0.4-0.45 m) and a curve segment (r 0.1-0.3 m at z = 0, 10 mm elements): a
    superconducting sheet or a thin magnetic layer (mu_r 100, 1 mm); a coaxial loop of radius 0.2 m at height zc, so
    that its wire passes zc from the curve."""
    c = {"name": "sheet", "path": {"segment": [[0.1, 0.0], [0.3, 0.0]]}, "mesh_size": 0.01}
    d = {"schema": "axionmultiphysics.design/1", "name": f"sheet_{kind}_{zc}",
         "regions": [{"name": "ring", "shape": {"rect": {"r": [0.4, 0.45], "z": [-0.05, 0.05]}},
                      "material": "superconductor"}],
         "superconductors": [{"body": "ring"}],
         "curves": [c], "mesh": {"size": 0.05, "domain_radius": 1.0},
         "background": {"type": "loop", "center": [0.0, 0.0, zc], "axis": [0.0, 0.0, 1.0], "radius": 0.2,
                        "ampere_turns": 1.0e3}}
    if kind == "sheet":
        c["material"] = "superconductor"
    else:
        c.update(material="mu100", thickness=0.001)
        d["materials"] = {"mu100": {"kind": "linear", "mu_r": 100.0}}
    return d


@pytest.mark.parametrize("kind", ["sheet", "layer"])
def test_2d_source_near_a_sheet_or_thin_layer(tmp_path, kind):
    """The curves that see the background (a superconducting sheet, a thin magnetic layer) are held to the same
    clearance as material: a loop's wire on the curve or 3 mm from it (within two diameters of the elements next to
    it, 10 mm) is refused naming the curve (before, both solved without a finding: the interaction potential with the
    wire on the sheet was 32.85 J against 0.0716 J at 30 mm); 30 mm away the design solves and the curve's indicator is
    reported under its name."""
    for zc in (0.0, 0.003):
        with pytest.raises(axmp.AxionMultiPhysicsError) as e:
            axmp.Design(sheet_design(kind, zc)).solve(tmp_path / f"{kind}_{zc}", verbose=0)
        assert e.value.code == "background.source_in_material", (e.value.code, str(e.value))
        det = e.value.details
        assert det["curve"] == "sheet" and det["distance_m"] < 2 * det["element_size_m"], det
    r = axmp.Design(sheet_design(kind, 0.03)).solve(tmp_path / f"{kind}_far", verbose=0)
    res = r.data["static"]["poloidal"]["background_source_resolution"]
    vals = {x["region"]: x for x in res["regions"]}
    print(kind, "30 mm:", res)
    assert "sheet" in vals and 0 < vals["sheet"]["value"] < vals["sheet"]["threshold"] == 1.5, res
    assert not C.near_findings(r)
