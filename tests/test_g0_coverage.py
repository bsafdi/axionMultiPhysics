"""Coverage criteria of the G0 iron and background entries, asserted on the reference record (docs/developer/g0.md).

An entry that is meant to exercise saturated iron must still do so in the recorded solve: a Newton iteration with a
line search through the knee, fields beyond the saturation induction, loss weights on an iron field side. Otherwise a
later change to the constitutive law could pass G0 without ever running the saturated path.

Part 1 reads the reference record (no build, seconds). Part 2 (AXMP_SLOW=1, needs the MPI build) solves the four
axisymmetric iron designs in process and measures the saturated volume fraction on a sampled grid. The bounds are wide
on purpose: they hold the entries to "saturates, and not everywhere", while tier B holds their digits.
"""
import json
import math
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# AXMP_COVERAGE_RECORD and AXMP_COVERAGE_DESIGNS point the test at a scratch copy of the record or of the designs, to
# show that it fails on a record or a design that no longer saturates the iron.
RECORD = Path(os.environ.get("AXMP_COVERAGE_RECORD") or ROOT / "tests" / "g0" / "baseline" / "lawrencium-x86_64-mpi")
DESIGNS = Path(os.environ.get("AXMP_COVERAGE_DESIGNS") or ROOT / "tests" / "g0" / "designs")


def _record():
    figures = json.loads((RECORD / "figures.json").read_text())
    tier_b = json.loads((RECORD / "tierB.json").read_text())
    return figures["figures"], figures["discrete"], tier_b["entries"]


FIG, DISC, TIERB = _record()


def _num(entry, pointer):
    assert entry in FIG, f"{entry}: no figures recorded"
    assert pointer in FIG[entry], f"{entry}: no figure {pointer}"
    return FIG[entry][pointer]


def _flag(entry, pointer):
    assert entry in DISC, f"{entry}: no discrete values recorded"
    assert pointer in DISC[entry], f"{entry}: no value {pointer}"
    return DISC[entry][pointer]


def _halving(entry, base):
    """Some line-search step of the recorded Newton history is below 1."""
    steps = [v for k, v in FIG[entry].items() if k.startswith(base + "/history/") and k.endswith("/step")]
    assert steps, f"{entry}: no line-search history under {base}"
    return min(steps) < 1


def _newton_2d(entry, base="/static/poloidal/solver"):
    assert _num(entry, base + "/newton_iterations") >= 3
    assert _halving(entry, base)
    assert _flag(entry, base + "/converged") is True


def _status(entry):
    assert entry in TIERB, f"{entry}: not in the tier-B record"
    return TIERB[entry]["status"]


def _strings(entry, prefix):
    return [v for k, v in DISC[entry].items() if k.startswith(prefix) and isinstance(v, str)]


def test_knee_iron_goes_through_the_knee():
    e = "design_iron_knee_axi"
    _newton_2d(e)
    assert _num(e, "/fields/by_region_T/core") > 1.3 * 1.5
    assert abs(_num(e, "/static/poloidal/solver/circuits/0/current_A")) > 1.0
    for ring in ("cu_ring", "pickup_ring"):
        assert _num(e, f"/pickup/losses/surfaces/{ring}/Gamma") > 0


def test_table_iron_goes_beyond_the_last_table_point():
    e = "design_iron_table_axi"
    _newton_2d(e)
    assert _num(e, "/fields/by_region_T/tube") > 1.7
    for ring in ("cu_ring", "pickup_ring"):
        assert _num(e, f"/pickup/losses/surfaces/{ring}/Gamma") > 0


def test_toroidal_secant_iterates_and_converges():
    e = "design_iron_toroidal_axi"
    n = _num(e, "/static/toroidal/solver/iron_secant_iterations")
    assert 2 <= n < 30, "30 is the cap of the secant iteration: reaching it means no convergence"
    assert _num(e, "/fields/by_region_T/block") > 1.2
    assert not [w for w in _strings(e, "/warnings") if "did not converge" in w]


def test_3d_iron_newton_is_saturated():
    e = "solve_3d_iron"
    assert _num(e, "/static/nonlinear/newton_iterations") >= 3
    assert _flag(e, "/static/nonlinear/converged") is True
    assert _num(e, "/fields/by_region_T/core") > 2 * 2.0
    for ring in ("pickup_ring", "cu_ring"):
        assert _num(e, f"/pickup/losses/surfaces/{ring}/Gamma_by_field_region/core") > 0


def test_mechanics_iron_is_saturated_and_has_a_mechanics_result():
    e = "design_mechanics_iron_axi"
    assert _num(e, "/static/poloidal/solver/newton_iterations") >= 3
    assert _num(e, "/fields/by_region_T/core") > 1.3 * 1.5
    assert any(k.startswith("/mechanics/") for k in FIG[e]), "no /mechanics figure recorded"


def test_critical_state_linearizes_iron_with_its_warning():
    e = "design_hts_iron_axi"
    assert any(w.startswith("critical-state analysis: iron is linearized") for w in _strings(e, "/warnings"))
    assert any(k.startswith("/hts/") for k in FIG[e]), "no /hts figure recorded"


# The magnetic body of each background entry must still respond to the background. The bound lies between the field in
# the body when the body is undriven (mu_r = 1: the background alone, measured with the same design) and the recorded
# field: ball of background_grid_axi 0.614 T undriven, 1.717 T recorded; block of background3d_uniform 0.509 / 1.479 T;
# ball of background3d_grid 0.599 / 1.619 T.
RESPONSE = {
    "design_background_grid_axi": ("/fields/by_region_T/ball", 1.2),
    "solve_3d_background_uniform": ("/fields/by_region_T/block", 1.0),
    "solve_3d_background_grid": ("/fields/by_region_T/ball", 1.1),
}


@pytest.mark.parametrize("e", ["design_background_grid_axi", "solve_3d_background_uniform",
                               "solve_3d_background_grid", "design_thin_layer_axi"])
def test_background_and_layer_entries_solve(e):
    assert _status(e) == 0


@pytest.mark.parametrize("e", sorted(RESPONSE))
def test_the_magnetic_body_responds_to_the_background(e):
    pointer, bound = RESPONSE[e]
    assert _num(e, pointer) > bound, f"{e}: the body's field is at the undriven value, the background no longer drives it"


def test_thin_layer_stays_clear_of_its_warning_thresholds():
    e = "design_thin_layer_axi"
    base = "/static/poloidal/thin_layers/0"
    assert _num(e, base + "/B_layer_max_T") < _num(e, base + "/B_sat_T")
    # a layer that no longer concentrates the flux (mu_r = 2 in the same design: 0.007 T) fails this; 0.804 T recorded
    assert _num(e, base + "/B_layer_max_T") > 0.4
    assert _num(e, base + "/min_h_perp_over_d") >= 4


def test_3d_background_iron_solves_above_saturation():
    """The 3D engine solves a background with nonlinear iron (the entry keeps its id): the same knee-law sphere (mu_r
    1000, B_sat 2 T, radius 0.12 m) in a uniform 1 T background, closed form 2.332 T inside, above B_sat. The entry's
    mesh is coarse (order 1, surface size 0.06 m), and the region's peak overshoots: 2.4303 T recorded (+4.2 %); bound
    10 %, about twice that. Newton converges with the Armijo line search of a background with a law."""
    e = "refused_background_iron_3d"
    assert _status(e) == 0
    assert _num(e, "/fields/by_region_T/ball") == pytest.approx(2.332, rel=0.1)
    assert _num(e, "/fields/by_region_T/ball") > 2.0
    assert _flag(e, "/static/nonlinear/converged") is True
    assert _flag(e, "/static/nonlinear/line_search") == "armijo"


def test_axisymmetric_background_iron_solves_above_saturation():
    """The axisymmetric engine solves a background with nonlinear iron (the entry keeps its id): a knee-law sphere
    (mu_r 1000, B_sat 2 T, radius 0.12 m) in a uniform 1 T background, whose interior field is uniform, 2.332 T, above
    B_sat (closed form: benchmarks/nonlinear_magnetic_reference.py, ellipsoid_axial with N = 1/3). The peak over the
    ball is that interior field to the discretization: 2.33255 T on the entry's mesh (2.4e-4 above it, measured with the
    MPI build); bound 3e-3, ten times that, rounded up."""
    e = "refused_background_iron_axi"
    assert _status(e) == 0
    assert _num(e, "/fields/by_region_T/ball") == pytest.approx(2.332, rel=3e-3)


# ------------------------------------------------------------------------------------------ Part 2, saturated volume
def _saturated_fraction(design_path, tmp_path, region_rect, threshold, n=120):
    """Volume fraction (weighted by r, a volume of revolution) of the rectangle with |B| above the threshold, on an
    n x n cell-centred grid, and the smallest sampled |B|."""
    import numpy as np

    import axionmultiphysics as axmp

    res = axmp.Design(json.loads(Path(design_path).read_text())).solve(tmp_path / "run", verbose=0)
    r0, r1, z0, z1 = region_rect
    rc = r0 + (np.arange(n) + 0.5) / n * (r1 - r0)
    zc = z0 + (np.arange(n) + 0.5) / n * (z1 - z0)
    R, Z = np.meshgrid(rc, zc)
    R, Z = R.ravel(), Z.ravel()
    smp = res.sample(R.tolist(), Z.tolist())
    B = np.sqrt(sum(np.asarray(smp[k]) ** 2 for k in ("Br", "Bz", "Bphi") if k in smp))
    return float(np.sum(R * (B > threshold)) / np.sum(R)), float(B.min())


needs_build = pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="solves the iron designs (AXMP_SLOW=1)")

# (design file, iron region's (r0, r1, z0, z1) from the design's own parameters, saturation threshold, bounds)
SATURATION = {
    "knee": ("iron_knee_axi.json", (0.0, 0.1, -0.2, 0.2), 1.5, (0.5, 0.95)),
    "table": ("iron_table_axi.json", (0.08, 0.12, -0.25, 0.25), 1.7, (0.5, 0.95)),
    "toroidal": ("iron_toroidal_axi.json", (0.22, 0.45, -0.08, 0.08), 1.2, (0.03, 0.5)),
    "mechanics": ("mechanics_iron_axi.json", (0.0, 0.1, -0.2, 0.2), 1.5, (0.5, 1.0)),
}


@needs_build
@pytest.mark.parametrize("name", sorted(SATURATION))
def test_iron_designs_saturate_and_not_everywhere(name, tmp_path):
    design, rect, threshold, (lo, hi) = SATURATION[name]
    frac, bmin = _saturated_fraction(DESIGNS / design, tmp_path, rect, threshold)
    assert lo < frac < hi, f"{name}: saturated volume fraction {frac:.3f} outside ({lo}, {hi})"
    if name in ("knee", "toroidal"):
        assert bmin < threshold, f"{name}: the whole region is above the threshold (min |B| {bmin:.3f} T)"
    assert math.isfinite(bmin)
