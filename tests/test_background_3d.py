"""The 3D MQS Psi with a uniform background, on a coarse model (default suite; the full-wave tests, including the
uniform background with the radiating boundary, are in tests/test_fullwave3d_background.py).

The model is benchmarks/fullwave3d_background.py's coax-in-a-solenoid with the coil removed (a mu_r = 1 region) in a
uniform 1 T background. The 3D MQS Psi must be the reciprocal form int (A_lab + A_bg) . B_pick: the primary form
int A_pick . B_lab cuts the background at the domain sphere and depends on the gauge, hence the mesh (it is kept as
checks.Psi_primary_form). The reciprocal form agrees with the axisymmetric engine's MQS Psi.

With AXMP_MPI=1: a superconducting sphere in a gradient background on rank counts whose partitions cut the sphere, at
order 2 on 2, 4 and 8 ranks (and order 3 on 8 with AXMP_SLOW=1), against one rank and the closed-form force and energy;
a rank count above the available MPI slots (AXMP_MPI_SLOTS, else SLURM_NTASKS) is skipped.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import axionmultiphysics as axmp

import _mpi_launch  # noqa: E402  (tests/_mpi_launch.py: the launcher and the slot count)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import fullwave3d_background as fb  # noqa: E402

pytestmark = pytest.mark.skipif(not axmp.build_info()["engine_3d"],
                                reason="needs the 3D engine (an MPI build; the wheels have none)")

MESH = {"order": 2, "size": 0.15, "surface_size": 0.05}
UNIFORM = {"type": "uniform", "Bz": 1.0}
MU0 = 4e-7 * math.pi


def test_uniform_background_mqs_psi_is_the_reciprocal_form(tmp_path):
    doc = fb.design(False, UNIFORM, fb.R1, (0.02,), mesh=MESH)
    doc.pop("fullwave")
    r = axmp.Design(doc).solve(tmp_path / "3d", verbose=0, mpi_ranks=4 if os.environ.get("AXMP_MPI") else 1)
    checks = r.data["checks"]
    psi = r.coupling["Psi_SI_H_T_m2"]
    primary = checks["Psi_primary_form"]
    print("3D MQS Psi", psi, "primary form / reported", primary["over_reported"], "warnings", r.data["warnings"])
    assert checks["Psi_reported_form"].startswith("reciprocal")
    assert psi == pytest.approx(abs(checks["Psi_A_lab_dot_B_pick"]), rel=1e-14)
    assert psi > 0   # oriented by the reported form
    assert primary["value_SI_H_T_m2"] == pytest.approx(primary["over_reported"] * psi, rel=1e-12)
    assert r.coupling["F_SI_T4_H2_m8"] == pytest.approx(psi ** 4 / r.coupling["L_p_H"] ** 2, rel=1e-12)
    if abs(primary["over_reported"] - 1) > 1e-3:
        assert any("primary form" in w for w in r.data["warnings"])
    # the axisymmetric engine reports the reciprocal form (its MQS Psi is int A_lab mu H_pick)
    d2 = fb.design(False, UNIFORM, fb.R1, (0.02,), axisymmetric=True)
    d2.pop("fullwave")
    axi = axmp.Design(d2).solve(tmp_path / "2d", verbose=0)
    print("axisymmetric MQS Psi", axi.coupling["Psi_SI_H_T_m2"])
    assert psi == pytest.approx(axi.coupling["Psi_SI_H_T_m2"], rel=1e-4)


def _gradient_grid(B0, G, half=1.5, step=0.5):
    """B = B0 z_hat + G (z z_hat - (x x_hat + y y_hat)/2) as an axisymmetric grid (B_r = -G r/2, B_z = B0 + G z). Its
    flux function psi = r^2 (B0 + G z)/2 is bilinear in (r^2, z), which the Hermite grid interpolates exactly."""
    n = int(round(half / step))
    r = [step * i for i in range(n + 1)]
    z = [step * i for i in range(-n, n + 1)]
    return {"type": "grid", "r": r, "z": z, "Br": [-0.5 * G * rr for zz in z for rr in r],
            "Bz_grid": [B0 + G * zz for zz in z for rr in r], "interpolation": "hermite"}


# order: mesh and the tolerances of the physics checks, about 2 times what one rank measures on that mesh (gmsh 4.15.2,
# Lawrencium; the infinity shell's layers keep either mesh near 16k elements): F_z and the transverse force relative to
# |F| (the volume form of the superconductor force), energy_J. The rank counts below cut the sphere
# (asserted). An average of the ranks' copies in place of the restriction was measured to spoil the sphere's inside on
# 2 and 4 ranks (energy_J +23 % and +34 %, forces and the field outside equal to one rank's), the inside and the
# surface on 8 ranks. Order 3 (315k DOFs, 4 min on one rank) runs with AXMP_SLOW.
_CUT_CASES = {
    2: {"mesh": {"order": 2, "size": 0.1, "surface_size": 0.04},   # +0.037 %, 0.17 %, -0.46 %
        "Fz": 1e-3, "Fxy": 4e-3, "W": 0.007},
    3: {"mesh": {"order": 3, "size": 0.2, "surface_size": 0.08},   # -0.28 %, 0.023 %, -0.03 %
        "Fz": 5e-3, "Fxy": 5e-4, "W": 6e-4},
}
_B0, _G, _R = 1.0, 1.0, 0.1
# points outside the sphere (1.3 R to 3 R)
_u = np.random.default_rng(7).normal(size=(120, 3))
_u /= np.linalg.norm(_u, axis=1)[:, None]
_OUTSIDE = _u * np.random.default_rng(8).uniform(1.3 * _R, 3.0 * _R, size=(120, 1))


def _cut_case(order, ranks):
    """One (order, ranks) case, skipped when the run cannot have its ranks (AXMP_MPI_SLOTS or SLURM_NTASKS)."""
    marks = []
    if order == 3:
        marks.append(pytest.mark.skipif(not os.environ.get("AXMP_SLOW"),
                                        reason="order 3: 4 min on one rank; set AXMP_SLOW=1"))
    slots = _mpi_launch.slots()
    marks.append(pytest.mark.skipif(slots is not None and ranks > slots,
                                    reason=f"{ranks} ranks need {ranks} MPI slots; {slots} available "
                                           "(AXMP_MPI_SLOTS, else SLURM_NTASKS)"))
    return pytest.param(order, ranks, marks=marks, id=f"order{order}-{ranks}ranks")


def _cut_design(order):
    return axmp.Design({"schema": "axionmultiphysics.design/1", "name": f"cut_sphere_o{order}", "symmetry": "3d",
                        "background": _gradient_grid(_B0, _G),
                        "regions": [{"name": "ball", "solid": {"sphere": {"center": [0.0, 0.0, 0.0], "radius": _R}},
                                     "material": "superconductor"}],
                        "mesh": _CUT_CASES[order]["mesh"]})


def _observed(res):
    s = res.sample(*_OUTSIDE.T)
    return {"W": res.data["static"]["energy_J"], "out": np.array([s["Bx"], s["By"], s["Bz"]]).T,
            "F": np.array(res.data["forces"]["superconductors"]["ball"]["F_N"]),
            "peaks": {k: res.data["fields"][k]["ball"]
                      for k in ("superconductor_surface_T", "superconductor_surface_regular_T")}}


@pytest.fixture(scope="module")
def _one_rank(tmp_path_factory):
    """The one-rank solve of each order, shared by that order's rank counts."""
    done = {}

    def get(order):
        if order not in done:
            r = _cut_design(order).solve(tmp_path_factory.mktemp(f"cut_o{order}_np1"), verbose=0)
            done[order] = (r.data["mesh"]["dofs"], _observed(r))
        return done[order]
    return get


@pytest.mark.skipif(not os.environ.get("AXMP_MPI"), reason="needs >= 2 MPI slots; set AXMP_MPI=1")
@pytest.mark.parametrize("order, ranks", [_cut_case(2, 2), _cut_case(2, 4), _cut_case(2, 8), _cut_case(3, 8)])
def test_superconductor_cut_by_the_partition_in_a_gradient_background(tmp_path, _one_rank, order, ranks):
    """A superconducting sphere (R = 0.1 m at the origin) in the gradient background B0 = 1 T, G = 1 T/m, solved on
    one rank and on a rank count whose partition cuts the sphere. With elements of order >= 2 the Nedelec DOFs inside a
    triangle shared by two ranks are related by an orientation block, not copied, so the prescribed values of the body
    DOFs (minus the background's interpolant) must be restricted to true DOFs, not averaged over the ranks' copies.

    Exact (scalar potential -B0 r P1 - (G/2) r^2 P2 outside, B_r = 0 on the sphere): no field inside; the force
    F = -(2 pi R^3/mu0) B0 G z_hat (the moment -(2 pi R^3/mu0) B0 z_hat times dB_z/dz); the energy of the reaction
    field, the background's inside plus the induced multipoles' outside, W = pi R^3 B0^2/mu0 + pi G^2 R^5/(3 mu0).
    The field inside is not sampled (sample gives zero inside a superconductor whatever the solve): energy_J, the
    reaction field's energy over the whole domain, the body included, is the check of the solve inside the body."""
    case = _CUT_CASES[order]
    F_exact = -(2 * math.pi * _R ** 3 / MU0) * _B0 * _G
    W_exact = math.pi * _R ** 3 * _B0 ** 2 / MU0 + math.pi * _G ** 2 * _R ** 5 / (3 * MU0)
    dofs1, o1 = _one_rank(order)
    rn = _cut_design(order).solve(tmp_path / f"np{ranks}", verbose=0, mpi_ranks=ranks)
    assert rn.data["mesh"]["mpi_ranks"] == ranks
    assert rn.data["mesh"]["dofs"] == dofs1
    body = rn.data["static"]["bodies"][0]
    assert body["names"] == ["ball"]
    assert body["mpi_ranks"] >= 2, "the partition must cut the sphere, else this test checks nothing"
    on = _observed(rn)
    print(f"order {order}: {ranks} ranks, the sphere on {body['mpi_ranks']}; energy 1 rank", o1["W"],
          f"{ranks} ranks", on["W"], "exact", W_exact, "; F 1 rank", o1["F"].tolist(), f"{ranks} ranks",
          on["F"].tolist(), "exact z", F_exact, "; max |dB| outside", np.abs(on["out"] - o1["out"]).max())
    # the physics, on either rank count: the closed-form energy and force
    for o in (o1, on):
        assert o["W"] == pytest.approx(W_exact, rel=case["W"])
        assert o["F"][2] == pytest.approx(F_exact, rel=case["Fz"])
        assert np.hypot(o["F"][0], o["F"][1]) < case["Fxy"] * abs(F_exact)   # zero by symmetry
    # the rank count changes only the solver's round-off (tolerances as in tests/test_mpi.py)
    assert on["W"] == pytest.approx(o1["W"], rel=1e-8)
    assert np.abs(on["out"] - o1["out"]).max() < 1e-7 * _B0
    assert np.abs(on["F"] - o1["F"]).max() < 1e-6 * abs(F_exact)
    for k, v in o1["peaks"].items():
        assert on["peaks"][k] == pytest.approx(v, rel=1e-6), k
