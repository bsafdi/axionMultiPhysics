"""The full-wave (RF) permeability of magnetic material at a static bias, 3D engine. The contract is that of
tests/test_fullwave_permeability_axi.py (read its docstring): an object-law region with reversible data enters the
curl-curl operator as nu = mu^-1 of mu_t(f,|B|) (I - b b^T) + mu_p(f,|B|) b b^T at the static total field, complex;
its magnetic loss is in R_bulk_ohm; the surface losses take H = nu curl E / (i omega) of the same operator on an iron
field side; the frequency derivatives (dZ_domega_H, L_eff_H, d_ImZ_domega_from_energy_H) include d nu / d omega or are
withheld; legacy laws keep the unbiased mu_r with its warning and no new output.

References: the linear design of the same value on the same mesh (isotropic real data); the axisymmetric engine on the
same geometry (complex data, the bias tensor), with tolerances from the same comparison of linear cores on the base
tree; centred differences of solved Z in frequency; the residual-gated power identity R_bulk = Re Z of a closed
structure.

The design is the geometry of the 3D full-wave design of the before/after harness with a copper
disk inside the core (tests/_fullwave_permeability_cases.py, ``biased_core``): its surface Gamma is all on the iron side.
Surface Gamma itself is not compared across the engines (on these order-1 meshes the ring's Gamma differs by a factor 2
between them even in vacuum, measured on the base tree; the pickup problem showed 32 % for a sleeve); only its relative change with
the core's permeability is. Needs the MPI build and AXMP_SLOW=1 (each
test solves two to six 3D designs; ranks from AXMP_TEST_RANKS, default 1). Tolerances: next to each constant, from
the base tree.
"""
from __future__ import annotations

import copy
import json
import os

import numpy as np
import pytest

import axionmultiphysics as axmp

import _fullwave_permeability_cases as C

ref = C.ref
pytestmark = [
    pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)"),
    pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="several 3D full-wave solves; set AXMP_SLOW=1"),
]
RANKS = int(os.environ.get("AXMP_TEST_RANKS", "1"))
LEGACY_WARNING = "3D full wave: iron uses its linear permeability mu_r (no static bias)"

# The relative change of the disk's Gamma with the core's permeability, 3D against 2D: Gamma(mu_a) / Gamma(mu_b) of
# each engine; measured with linear cores on the base tree: mu_r 20 over 10: 1.1e-2 (coil), 1.7e-2
# (frame); 10 over 2: 2.6e-2, 1.6e-2. 0.25 (10x the largest, rounded down; ceiling: the plant
# "H = curl E / (i omega Re mu)" on the iron side moves the complex case by |mu|^2 / (Re mu)^2 = 2 at a fixed field).
TOL_GAMMA_RATIO_3D2D = 0.25
# One operator assembled two ways (element constant, point values), the GMRES gated at a true relative residual of 1e-6
# (typically 1e-10): measured on the base tree between a legacy knee core and a linear core of the same mu_r, whose
# operators are identical and whose static sources differ. Measured on the implementation (4 ranks):
# isotropic data 20 against the linear core of 20 bit-identical (0) in Z and every Gamma, as the legacy pair. 1e-10
# leaves room for the order of threaded sums (1e-14 .. 1e-13 measured between threaded runs of one 2D design).
TOL_SAME_OPERATOR_3D = 1e-10
# 3D (order 1) against the axisymmetric engine (order 2) on the same geometry: dZ = Z(core) - Z(vacuum core) of each
# engine; measured with linear cores of mu_r 2, 10, 20, 30 on the base tree: coil bias
# 4.4e-2, 4.1e-2, 3.3e-2, 2.8e-2; frame (toroidal) bias 7.1e-2, 5.5e-2, 4.4e-2, 3.9e-2 (the order-1 mesh; largest for
# the smallest mu). Ten times would exceed what separates the plants, so the ceiling decides: the premise of the
# tensor test requires the wrong isotropic tensor to be more than 3 TOL_3D2D away; 0.15 (2.1x the largest).
TOL_3D2D = 0.15
# R_bulk_ohm (a field integral) against Re Z (from the port) in a closed lossy structure: the port's Re Z is resolved
# to about rho |X| with the true residual rho <= 1e-6 (docs/design_format.md, Re_Z_unresolved); asserted relative to
# Re Z where Re Z > 1e-3 |X|. Measured on the implementation (4 ranks): 5.3e-12, with rho 2.1e-10 and Re Z / |X| 0.196,
# so the residual's bound rho |X| / Re Z is 1.1e-9. 10x that bound (10x the measured value would lie below what another
# rank count's residual allows); the plant without the magnetic loss moves it by 1.
TOL_BULK_3D = 1e-8
# dZ/d omega against centred differences of Z at f (1 +- 1e-3): truncation (1e-3)^2, the residual's noise below
# 1e-10 / 2e-3. Measured on the implementation (4 ranks): dZ_domega_H 2.3e-8 (lossy data), 5.7e-9 (lossless), L_eff_H
# 1.5e-9, 3.5e-9, and the linear core's own dZ_domega_H 2.3e-8 against its differences: the differences' truncation.
# 10x the largest, rounded; the omitted d nu / d omega term moves the derivative by 5.2e-3 (lossless) and 8.7e-2 (lossy),
# which the premise asserts above 10 TOL_DZDW.
TOL_DZDW = 2e-7

_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("fw_permeability_3d")

    def run(doc: dict):
        key = json.dumps(doc, sort_keys=True)
        if key not in _SOLVED:
            kw = {"mpi_ranks": RANKS} if doc.get("symmetry") == "3d" else {}
            _SOLVED[key] = axmp.Design(copy.deepcopy(doc)).solve(root / f"s{len(_SOLVED)}", verbose=0, **kw)
        return _SOLVED[key]

    return run


def dZ(solve, material, three_d, **kw):
    """Z(core) - Z(vacuum core) per row, and the two results."""
    r = solve(C.biased_core(material, three_d=three_d, **kw))
    v = solve(C.biased_core(None, three_d=three_d, **kw))
    return np.array([C.Z(a) - C.Z(b) for a, b in zip(C.rows(r), C.rows(v))]), r, v


def gamma_disk(row, three_d):
    """Gamma of the copper disk inside the core (iron on the field side of all its faces)."""
    g = row["surface_Gamma"]["disk"]
    if three_d:
        by = row["surface_losses"]["surfaces"]["disk"]["Gamma_by_field_region"]
        assert set(by) <= {"core"} and C.rel(sum(by.values()), g) < 1e-12, by
    return g


def gamma_ratio(solve, a, b, three_d, **kw):
    """Gamma of the disk with material a over that with material b, first sweep row."""
    ra = solve(C.biased_core(a, three_d=three_d, **kw))
    rb = solve(C.biased_core(b, three_d=three_d, **kw))
    return gamma_disk(C.rows(ra)[0], three_d) / gamma_disk(C.rows(rb)[0], three_d)


def reports_reversible(res):
    assert res.data["fullwave"]["small_signal"]["fe"]["model"] == "reversible"
    assert LEGACY_WARNING not in res.data["warnings"], res.data["warnings"]
    assert "law.small_signal_unmodelled" not in C.finding_codes(res)


# --------------------------------------------------------------------------------- the complex scalar first
def test_isotropic_real_data_are_the_linear_operator_3d(solve):
    """Reversible data mu_p = mu_t = 20 (real, constant) give the operator of a linear core of mu_r 20 on
    the same mesh: Z and the surface Gamma of every surface, the disk inside the core included (surface_loss_mu).
    Plants: the object law's unbiased initial permeability (1e4) in the operator or in the surface losses."""
    r = solve(C.biased_core(C.obj(20.0, 20.0), three_d=True))
    lin = solve(C.biased_core(C.linear(20.0), three_d=True))
    reports_reversible(r)
    assert C.max_rel(C.Zs(r), C.Zs(lin)) < TOL_SAME_OPERATOR_3D
    for a, b in zip(C.rows(r), C.rows(lin)):
        for k, g in b["surface_Gamma"].items():
            assert C.rel(a["surface_Gamma"][k], g) < TOL_SAME_OPERATOR_3D, (k, a["surface_Gamma"], b["surface_Gamma"])
        assert C.rel(gamma_disk(a, True), gamma_disk(b, True)) < TOL_SAME_OPERATOR_3D


MU_ISO = 10.0 + 10.0j


def test_complex_core_losses_against_the_axisymmetric_engine_3d(solve):
    """Isotropic complex data: the 3D magnetic loss is R_bulk_ohm = Re Z (closed sphere, PEC: no other
    loss); dZ agrees with the axisymmetric engine; the disk's Gamma relative to that of a linear core of Re(mu) agrees
    with the axisymmetric engine's ratio. Plants: the real part only (Re Z = 0), the magnetic loss missing from
    R_bulk_ohm, Gamma's H with mu0 or Re(mu) (the ratio moves by up to 2)."""
    d3, r3, v3 = dZ(solve, C.obj(MU_ISO, MU_ISO), True)
    d2, r2, v2 = dZ(solve, C.obj(MU_ISO, MU_ISO), False)
    reports_reversible(r3)
    for row in C.rows(r3):
        assert row["Z_re_ohm"] > 1e-3 * abs(row["Z_im_ohm"]), row
        assert C.rel(row["R_bulk_ohm"], row["Z_re_ohm"]) < TOL_BULK_3D, row
    assert C.max_rel(d3, d2) < TOL_3D2D, (d3, d2)
    lin = C.linear(MU_ISO.real)
    g3, g2 = gamma_ratio(solve, C.obj(MU_ISO, MU_ISO), lin, True), gamma_ratio(solve, C.obj(MU_ISO, MU_ISO), lin, False)
    assert C.rel(g3, g2) < TOL_GAMMA_RATIO_3D2D, (g3, g2)


MU_P, MU_T = 2.0 + 1.0j, 30.0 + 5.0j


@pytest.mark.parametrize("bias", ["coil", "toroidal"])
def test_bias_tensor_core_against_the_axisymmetric_engine_3d(solve, bias):
    """Anisotropic complex data at the static field of a coil (poloidal: mostly along the readout field in
    the core, with radial parts near its ends) or of a winding frame (toroidal: across the readout field everywhere):
    the 3D dZ equals the axisymmetric engine's. The premise, in the axisymmetric engine, shows that the isotropic tensor
    of the value that should not dominate (mu_t with the coil, mu_p with the frame) is more than 3 TOL_3D2D away, so a
    swap, an isotropic tensor or a lost direction fails one of the two cases."""
    d3, r3, _ = dZ(solve, C.obj(MU_P, MU_T), True, bias=bias)
    d2, _, _ = dZ(solve, C.obj(MU_P, MU_T), False, bias=bias)
    reports_reversible(r3)
    other = MU_T if bias == "coil" else MU_P
    di, _, _ = dZ(solve, C.obj(other, other), False, bias=bias)
    assert C.max_rel(di, d2) > 3 * TOL_3D2D, (other, di, d2)
    assert C.max_rel(d3, d2) < TOL_3D2D, (d3, d2)


@pytest.mark.parametrize("bias", ["coil", "toroidal"])
def test_axisymmetric_engine_on_the_linear_path_3d(solve, bias):
    """Runs on the base tree: linear cores of mu_r 2, 10, 20 and 30 in both engines (the windings are vacuum to the
    RF field; their two shapes give two meshes). Sets TOL_3D2D (dZ) and TOL_GAMMA_RATIO_3D2D (the disk's Gamma for
    mu_r 20 over 10, and 10 over 2)."""
    worst = []
    for mu in (2.0, 10.0, 20.0, 30.0):
        d3, r3, v3 = dZ(solve, C.linear(mu), True, bias=bias)
        d2, r2, v2 = dZ(solve, C.linear(mu), False, bias=bias)
        e = C.max_rel(d3, d2)
        print(f"\nbiased core linear mu {mu}: dZ 3D {d3[0]:.5e} 2D {d2[0]:.5e} rel {e:.3e}; Gamma(disk) 3D "
              f"{gamma_disk(C.rows(r3)[0], True):.5e} 2D {gamma_disk(C.rows(r2)[0], False):.5e}")
        worst.append(e)
    for a, b in ((20.0, 10.0), (10.0, 2.0)):
        g3 = gamma_ratio(solve, C.linear(a), C.linear(b), True, bias=bias)
        g2 = gamma_ratio(solve, C.linear(a), C.linear(b), False, bias=bias)
        print(f"\nGamma(disk) mu {a} / mu {b}: 3D {g3:.5e} 2D {g2:.5e} rel {C.rel(g3, g2):.3e}")
        worst.append(C.rel(g3, g2))
    assert max(worst[:4]) < TOL_3D2D and max(worst[4:]) < TOL_GAMMA_RATIO_3D2D, worst


# ------------------------------------------------------------------------------ dispersive data: d / d omega
F0 = C.CORE3D_FREQ
DZDW_FREQS = [F0 * (1 - 1e-3), F0, F0 * (1 + 1e-3)]
DZDW_ROWS = [3.0e6, 3.0e7]          # F0 lies between two rows: the interpolant is smooth there


def _dispersive(f, B=0.0):
    return complex(ref.debye(f, 40.0, 4.0, 1.0e7))


@pytest.mark.parametrize("loss", ["lossy", "lossless"])
def test_frequency_derivatives_with_dispersive_data_3d(solve, loss):
    """With frequency-dependent data nu depends on omega, so dZ/d omega has a term in d nu / d omega
    (the stiffness and the PML derivative tensors). Every reported derivative must be the derivative
    of the solved Z: dZ_domega_H (when its scope says exact) and d_ImZ_domega_from_energy_H (the energy identity of a
    non-dispersive lossless structure, which a dispersive one does not satisfy) against centred differences; or they
    are withheld. "lossless": the real part of the Debye data only (dispersive, no loss)."""
    fn = _dispersive if loss == "lossy" else (lambda f, B=0.0: complex(_dispersive(f).real))
    r = solve(C.biased_core(C.obj(fn, fn, f_rows=DZDW_ROWS), three_d=True, freqs=DZDW_FREQS))
    rw = C.rows(r)
    z = [C.Z(x) for x in rw]
    w = [2 * np.pi * x["f_Hz"] for x in rw]
    fd = (z[2] - z[0]) / (w[2] - w[0])
    # premise: the data's dispersion moves Z (a derivative without d nu / d omega would be wrong by about this much)
    lin = solve(C.biased_core(C.linear(fn(F0).real), three_d=True, freqs=DZDW_FREQS))
    zl = [C.Z(x) for x in C.rows(lin)]
    fd_lin = (zl[2] - zl[0]) / (w[2] - w[0])
    assert C.rel(fd, fd_lin) > 10 * TOL_DZDW, (fd, fd_lin)
    mid = rw[1]
    if "dZ_domega_H" in mid and str(mid.get("dZ_domega_scope", "")).startswith("exact"):
        d = mid["dZ_domega_H"]
        dz = complex(d["re"][0][0], d["im"][0][0])
        assert C.rel(dz, fd) < TOL_DZDW, (dz, fd, mid.get("dZ_domega_scope"))
    if "d_ImZ_domega_from_energy_H" in mid:
        d = mid["d_ImZ_domega_from_energy_H"]
        assert C.rel(complex(d["re"][0][0], d["im"][0][0]).real, fd.imag) < TOL_DZDW, (d, fd)
    if "L_eff_H" in mid:      # L + (omega/2) dL/d omega with the solved L(omega)
        L = [-zz.imag / ww for zz, ww in zip(z, w)]
        L_eff = L[1] + (w[1] / 2) * (L[2] - L[0]) / (w[2] - w[0])
        assert C.rel(mid["L_eff_H"], L_eff) < TOL_DZDW, (mid["L_eff_H"], L_eff)


# ----------------------------------------------------------------------------------------------- legacy
SATURATED_NI = 3.0e5


def test_legacy_full_wave_keeps_the_unbiased_mu_r_3d(solve):
    """Runs on the base tree. A legacy knee core saturated by the coil (B_sat 2 T): the 3D full wave keeps mu_r
    (1000) with its warning: Z and the surface Gamma equal those of a linear core of mu_r 1000 on the same mesh, and no
    new output. Plants: the secant at the static field for legacy laws (fw3d_secant); the surface losses with mu0 on
    the iron side (fw3d_gamma_mu0)."""
    r = solve(C.biased_core(C.KNEE, three_d=True, NI=SATURATED_NI))
    lin = solve(C.biased_core(C.linear(1000.0), three_d=True, NI=SATURATED_NI))
    assert LEGACY_WARNING in r.data["warnings"], r.data["warnings"]   # decided over all ranks
    assert "small_signal" not in r.data["fullwave"]
    assert not [c for c in C.finding_codes(r) if (c or "").startswith("law.")]
    nl = r.data["static"].get("nonlinear", {})
    assert nl.get("newton_iterations", 0) >= 2, nl             # the core is saturated: the knee is used
    e = C.max_rel(C.Zs(r), C.Zs(lin))
    g = max(C.rel(gamma_disk(a, True), gamma_disk(b, True)) for a, b in zip(C.rows(r), C.rows(lin)))
    print(f"\nlegacy knee saturated vs linear 1000 (3D): Z {e:.2e}, Gamma(disk) {g:.2e}")
    assert e < TOL_SAME_OPERATOR_3D and g < TOL_SAME_OPERATOR_3D


# ---------------------------------------------------------------------------------------------- the marks
def test_full_wave_marks_with_object_laws_3d(solve):
    """The bias tensor and the magnetic source both come from the static state: a non-converged
    static solve leaves the 3D full-wave block its own status ("provisional") and adds static_status."""
    doc = C.biased_core(C.obj(MU_P, MU_T), three_d=True, NI=SATURATED_NI)
    doc["solver"] = {"static": {"max_iterations": 1}}
    r = solve(doc)
    fw = r.data["fullwave"]
    assert r.data.get("status") == "not_converged"
    assert fw.get("status") == "provisional" and fw.get("static_status") == "not_converged", fw.get("status")
    assert C.rows(r)
