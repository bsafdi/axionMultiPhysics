"""Small-signal models of the pickup problems and the inductances of designs with nonlinear iron, axisymmetric engine.

The pickup problem is the linearization of the static problem about its converged state. For an object law
(``"bh": {"law": ...}``) the default model is ``"differential"``: the tangent dH/dB of the law at the static field,
which is the differential reluctivity along the bias and the secant one across it. ``"small_signal": {"model":
"secant"}`` selects nu(|B|) I. Legacy string laws (``"bh": "knee"``, ``"bh": "table"``) keep the secant in every
consumer, with no new output. The inductances of a design with an object law: incremental (from the tangent) for every
design, apparent (linkage over current) only without a background.

References (tests/reference/small_signal_reference.py; tests/_small_signal_cases.py), none of which calls engine code:

* closed forms: a toroidal core biased by a toroidal winding and read out by a port (the bias and the small signal are
  toroidal: H = NI/(2 pi r) exactly), dL = (h/2pi) int (mu_inc - mu0) dr/r; a sphere in a uniform bias, whose
  response along the bias is that of a linear sphere of relative permeability mu_d,r (here: the same engine's linear
  path on the same mesh); a ring in a coaxial iron sleeve (straight-wire field over the torus, O((rho/R)^2));
* the finite-difference reference: the incremental inductance of a superconducting body is the derivative of its
  static flux with respect to its static current, from static solves of the same design (the static solve's Newton
  tangent is the law's tangent, so on one mesh the two agree to the Newton tolerance and the truncation error);
* the linear path of the engine (a linear material at the incremental permeability, on the same mesh).

Tolerances: stated next to each constant, with the value measured on the reference platform (lr7, MPI build) where
the legacy analogue runs, or the argument.

The tests of the legacy forms and of the finite-difference machinery need no object law; the others need the object
B-H table and its small-signal models.
"""
from __future__ import annotations

import copy
import json
import os

import numpy as np
import pytest

import axionmultiphysics as axmp

import _small_signal_cases as C

ref = C.ref

MU0 = C.MU0
SLOW = pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="slow (set AXMP_SLOW=1)")
UNMODELLED = "law.small_signal_unmodelled"

# ---------------------------------------------------------------------------------------------- tolerances
# Ring core: the engine's dL is its quadrature of (mu_inc - mu0) (G/r)^2 over the core's elements (G is exact: one
# level in the cavity); the reference is adaptive quadrature to 1e-13. Measured with the legacy table (secant) on the
# base tree: see TOL_RING_CORE_MEASURED; the object table's derivative has kinks at its resampling nodes, so its
# quadrature error is larger; ceiling 1e-3 (the secant/differential ratio here is 3 to 40). Measured: 1.3e-9 and
# 2.3e-11 (legacy table, secant, base tree).
TOL_RING_CORE = 2e-4
# Gamma on a face whose field side is iron, in the toroidal (port) problem: H = G/r exactly, the same with any
# permeability; the engine divides the B it formed with one permeability by the same permeability.
TOL_GAMMA_TOROIDAL = 1e-11
# Finite differences of the static solve against the pickup problem (same mesh, same tangent): Richardson-extrapolated
# central differences; the measured truncation estimate is asserted below 1e-6 separately; the linear path on the
# base tree measured FD against L_p at 5.8e-13 (cylinder) and 1.5e-13 (sleeve); the truncation estimate of the legacy
# knee (a kink at B_sat inside the core) 8.2e-7, of the legacy table 5.8e-8. Asserted: truncation below 2e-6, FD 1e-5.
TOL_FD = 1e-5
TOL_FD_TRUNCATION = 2e-6
# L_p from the energy and from the fluxoid: one linear operator, its quadratic form and its solution (the existing
# check "pickup inductance: flux vs energy"; 8e-9 on the linear path).
TOL_LP_TWO_WAYS = 1e-7
# Sphere along the bias against the linear sphere at mu_d,r (same mesh): the l = 3 part of the ring's field sees the
# anisotropic tangent (relative weight (a/R)^4 = 3.2e-4) and the static field's discretization (the bias is uniform to
# the mesh's accuracy). Measured for the secant on the base tree (knee at 1 T, the secant vs the linear sphere at
# mu_s,r): 1.76e-3 (7e-13 below the knee, where both are the same linear operator); tolerance 3.4 x measured.
TOL_SPHERE = 6e-3
# Sleeve: the straight-wire closed form misses O((rho_i/R)^2) = 1.4 %; measured on the linear path with a constant
# permeability on the base tree: 3.3e-4 (mu_r 10) and 2.6e-3 (mu_r 300); with the r-dependent secant of the legacy
# laws (transverse bias): 1.07e-2 (knee) and 9.8e-3 (table); Gamma against the vacuum sleeve's: 9.9e-3, 1.09e-2 (linear),
# 6.5e-3, 7.1e-3 (legacy, transverse). Tolerance about 3 x the largest measured, ceiling 5 %.
TOL_SLEEVE = 0.03
TOL_SLEEVE_GAMMA = 0.03
# The parallel sleeve far beyond saturation (mu_d = mu0 in the whole sleeve): Gamma against the vacuum sleeve's,
# measured 2.4e-3 on the stub (legacy table at the same bias); 4x.
TOL_SLEEVE_GAMMA_FAR = 1e-2
# Gamma on a wall oblique to the bias against the integral of |H_t|^2 from fields sampled just inside the iron with the
# reference tangent: the engine integrates the same fields with its own face rule; set from the measurement below.
TOL_GAMMA_OBLIQUE = 2e-3
# Transverse arrangements: the differential and the secant models are the same operator (the tangent's transverse
# component is the secant); identical arithmetic up to one rounding per point. Also the bound for two solves of the
# same operator: with more than one OpenMP thread the engine's assembly sums in a run-dependent order (measured on
# the base operators too: L_p of a linear, a legacy and an object-law design varies by 1e-14 to 1e-13 between runs
# with two threads; bitwise equal with one).
TOL_SAME_OPERATOR = 1e-12


_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("small_signal_axi")

    def run(doc: dict):
        key = json.dumps(doc, sort_keys=True)
        if key not in _SOLVED:
            _SOLVED[key] = axmp.Design(copy.deepcopy(doc)).solve(workdir=str(root / f"s{len(_SOLVED)}"), verbose=0)
        return _SOLVED[key]

    return run


def static_converged(res):
    st = res.data["static"]
    for part in ("poloidal", "toroidal"):
        if part in st and "solver" in st[part]:
            assert st[part]["solver"].get("converged", True), st[part]["solver"]


# =============================================================================================== A. ring core
# The object table's knee is near H = 160 A/m: at H = 300 A/m the differential relative permeability is about 1.2e3
# and the secant one 3.5e3; at 3e4 A/m, 1.3 and 54.
RING_BIASES = [300.0, 3.0e4]


def _ring_dL(solve, material, H_mid, block=True):
    NI = C.ring_core_NI(H_mid)
    res = solve(C.ring_core(material, NI, block=block))
    vac = solve(C.ring_core(C.VACUUM, NI, block=block))
    static_converged(res)
    return res, vac, C.pickup(res)["L_p_H"] - C.pickup(vac)["L_p_H"]


@pytest.mark.parametrize("H_mid", RING_BIASES)
def test_ring_core_port_readout_is_incremental(solve, H_mid):
    """A toroidal core in the toroidal field of its bias winding, read out by a coaxial port: the small
    signal is parallel to the bias everywhere, so the core adds (h/2pi) int (mu_d - mu0) dr/r to L_p with the default
    model and (h/2pi) int (mu_s - mu0) dr/r with "secant". Before the small-signal models the object law reaches the
    secant (L_p too large by the ratio of the two integrals, 2.9 and 40)."""
    law = C.law_of(C.object_law())
    r0, r1 = C.RING_CORE["r"]
    h = C.RING_CORE["z"][1] - C.RING_CORE["z"][0]
    cf = ref.ring_core_increment(law, C.ring_core_NI(H_mid), r0, r1, h)
    res, _, dL = _ring_dL(solve, C.object_law(), H_mid)
    _, _, dL_sec = _ring_dL(solve, C.object_law("secant"), H_mid)
    res_diff, _, _ = _ring_dL(solve, C.object_law("differential"), H_mid)
    print(f"H {H_mid}: dL {dL:.6e} cf {cf['differential']:.6e} secant {dL_sec:.6e} cf {cf['secant']:.6e}")
    assert dL == pytest.approx(cf["differential"], rel=TOL_RING_CORE)
    # the default model is "differential": the same solve
    assert C.pickup(res_diff)["L_p_H"] == pytest.approx(C.pickup(res)["L_p_H"], rel=TOL_SAME_OPERATOR)
    assert dL_sec == pytest.approx(cf["secant"], rel=TOL_RING_CORE)
    assert cf["secant"] > 2.5 * cf["differential"]  # premise: the two models differ here


@pytest.mark.parametrize("H_mid", [400.0, 2.0e4])
def test_legacy_ring_core_keeps_the_secant(solve, H_mid):
    """Legacy string laws keep the secant: the same arrangement with the legacy table gives the secant closed
    form, not the differential one. Runs on the base tree."""
    law = C.law_of(C.LEGACY_TABLE)
    r0, r1 = C.RING_CORE["r"]
    h = C.RING_CORE["z"][1] - C.RING_CORE["z"][0]
    cf = ref.ring_core_increment(law, C.ring_core_NI(H_mid), r0, r1, h)
    res, _, dL = _ring_dL(solve, C.LEGACY_TABLE, H_mid)
    print(f"H {H_mid}: dL {dL:.10e} secant cf {cf['secant']:.10e} rel {C.rel(dL, cf['secant']):.3e}; "
          f"differential cf {cf['differential']:.6e}")
    assert dL == pytest.approx(cf["secant"], rel=TOL_RING_CORE)
    assert abs(dL - cf["differential"]) > 0.2 * cf["secant"]
    assert "small_signal" not in C.pickup(res)
    assert UNMODELLED not in C.finding_codes(res)
    assert "inductance" not in res.data["static"]


@pytest.mark.parametrize("material", ["object", "legacy"])
def test_ring_core_gamma_does_not_depend_on_the_model(solve, material):
    """Gamma of a copper block on the core's top face (iron on the field side of its lower face): in the toroidal
    readout problem H = G/r in the cavity whatever the permeability, so Gamma equals the vacuum core's to round-off
    for every model. A surface-loss weight that divides by another permeability than the solve used (the secant where
    the solve used the tangent) misses by (mu_d/mu_s)^2. The legacy case needs no object law; the object law's case
    tests its small-signal models."""
    mats = [C.LEGACY_TABLE] if material == "legacy" else [C.object_law(), C.object_law("secant")]
    for H_mid in (RING_BIASES if material == "object" else [400.0, 2.0e4]):
        for mat in mats:
            res, vac, _ = _ring_dL(solve, mat, H_mid)
            g, g0 = C.gamma(res, "block"), C.gamma(vac, "block")
            print(f"{material} H {H_mid}: Gamma {g:.15e} vacuum {g0:.15e} rel {C.rel(g, g0):.2e}")
            assert g == pytest.approx(g0, rel=TOL_GAMMA_TOROIDAL)


@pytest.mark.parametrize("H_mid", RING_BIASES)
def test_ring_core_winding_inductances(solve, H_mid):
    """The bias winding's inductances per turn squared (static.inductance): the incremental one exceeds
    the vacuum core's 2 W_vac/(NI)^2 by the differential closed form, the apparent one (linkage over current) by the
    secant closed form; both defined (no background); one winding, a 1x1 matrix."""
    law = C.law_of(C.object_law())
    r0, r1 = C.RING_CORE["r"]
    h = C.RING_CORE["z"][1] - C.RING_CORE["z"][0]
    NI = C.ring_core_NI(H_mid)
    cf = ref.ring_core_increment(law, NI, r0, r1, h)
    res = solve(C.ring_core(C.object_law(), NI))
    vac = solve(C.ring_core(C.VACUUM, NI))
    L_vac = 2 * vac.data["static"]["toroidal"]["energy_J"] / NI ** 2
    ind = res.data["static"]["inductance"]
    assert ind["windings"] == ["bias"]
    inc = np.asarray(ind["incremental_H_per_turn2"], float)
    assert inc.shape == (1, 1)
    app = ind["apparent_H_per_turn2"]
    assert app is not None and len(app) == 1
    print(f"H {H_mid}: incremental {inc[0, 0] - L_vac:.6e} cf {cf['differential']:.6e}; "
          f"apparent {app[0] - L_vac:.6e} cf {cf['secant']:.6e}")
    assert inc[0, 0] - L_vac == pytest.approx(cf["differential"], rel=TOL_RING_CORE)
    assert app[0] - L_vac == pytest.approx(cf["secant"], rel=TOL_RING_CORE)
    # the readout port encloses the same core: the core's share of L_p is the winding's incremental share
    _, _, dL = _ring_dL(solve, C.object_law(), H_mid)
    assert inc[0, 0] - L_vac == pytest.approx(dL, rel=TOL_RING_CORE)


def test_port_readout_over_a_poloidal_bias_is_secant(solve):
    """The ring core in a uniform axial background with no toroidal winding: the port's small signal is
    toroidal, transverse to the poloidal bias, so the default model is the secant operator (L_p and Gamma equal the
    "secant" model's to round-off). A tangent applied isotropically gives dB/dH here."""
    res = solve(C.ring_core(C.object_law(), 0.0, B0=0.2))
    sec = solve(C.ring_core(C.object_law("secant"), 0.0, B0=0.2))
    static_converged(res)
    print(f"L_p {C.pickup(res)['L_p_H']:.15e} secant {C.pickup(sec)['L_p_H']:.15e}")
    assert C.pickup(res)["L_p_H"] == pytest.approx(C.pickup(sec)["L_p_H"], rel=TOL_SAME_OPERATOR)
    assert C.gamma(res, "block") == pytest.approx(C.gamma(sec, "block"), rel=TOL_SAME_OPERATOR)


def test_small_signal_report(solve):
    """pickup.small_signal names the model of each object-law material and where it came from; legacy
    materials are not listed (a design with only legacy laws has no such key: test_legacy_ring_core_keeps_the_secant)."""
    NI = C.ring_core_NI(300.0)
    rep = C.pickup(solve(C.ring_core(C.object_law(), NI)))["small_signal"]
    assert rep["fe"]["model"] == "differential" and rep["fe"]["source"] == "default", rep
    rep = C.pickup(solve(C.ring_core(C.object_law("secant"), NI)))["small_signal"]
    assert rep["fe"]["model"] == "secant" and rep["fe"]["source"] == "given", rep
    rep = C.pickup(solve(C.ring_core(C.object_law("differential"), NI)))["small_signal"]
    assert rep["fe"]["model"] == "differential" and rep["fe"]["source"] == "given", rep


# =============================================================================================== B. sleeve
SLEEVE_BIASES = [300.0, 3.0e4]


def _sleeve_pair(solve, material, *, parallel: bool, H_mid: float):
    kw = {"I0": C.sleeve_I0(H_mid)} if parallel else {"NI": C.sleeve_NI(H_mid)}
    res = solve(C.sleeve(material, **kw))
    vac = solve(C.sleeve(C.VACUUM, **kw))
    static_converged(res)
    return res, vac


def _fd_sleeve(solve, material, I0):
    """FD of the ring's static flux in its own static current about I0 (parallel bias)."""
    delta = 1e-3 * I0
    return C.fd_pickup(solve, lambda cur: C.sleeve(material, I0=I0, wire_current=cur), I0, delta,
                       lambda r: C.body_flux_2d(r, "wire"))


@pytest.mark.parametrize("H_mid", SLEEVE_BIASES)
def test_sleeve_parallel_bias_is_incremental(solve, H_mid):
    """A ring in a coaxial iron sleeve, biased by its own static current: the small signal is parallel to
    the bias in the sleeve. (1) L_p is the derivative of the ring's static flux in its current (finite differences of
    static solves, same mesh). (2) L_p from the energy equals L_p from the fluxoid. No closed form here: where the
    tangent is strongly anisotropic (mu_s/mu_d of 3 to 400), the toroidal asymmetry of the bias (about +-10 % around
    the wire) and the steep dependence of mu_d on it steer the small signal, so the straight-wire field does not hold
    (measured on the stub with the legacy table: Gamma 45 % above the vacuum sleeve's, mu_d,r from 18 to 100 around
    the wire; section 5 of the SPEC). The secant along the bias misses (1) by a factor 9 to 40."""
    mat = C.object_law()
    I0 = C.sleeve_I0(H_mid)
    res = solve(C.sleeve(mat, I0=I0))
    static_converged(res)
    pk = C.pickup(res)
    fd = _fd_sleeve(solve, mat, I0)
    print(f"H {H_mid}: L_p {pk['L_p_from_flux_H']:.10e} FD {fd['L_H']:.10e} (trunc {fd['truncation_estimate']:.1e})")
    assert fd["truncation_estimate"] < TOL_FD_TRUNCATION, fd
    assert pk["L_p_from_flux_H"] == pytest.approx(fd["L_H"], rel=TOL_FD)
    assert pk["L_p_H"] == pytest.approx(pk["L_p_from_flux_H"], rel=TOL_LP_TWO_WAYS)


# far beyond the data: H about 6.7e5 to 2e6 A/m in the sleeve, B above the blend's end (2.38 T) everywhere, so
# mu_d = mu0 exactly in the whole sleeve and the tangent is only mildly anisotropic (mu_s,r about 2.6)
H_FAR = 1.0e6


def test_sleeve_far_beyond_saturation_is_transparent_along_the_bias(solve):
    """The parallel sleeve where the bias is beyond the law's data and blend everywhere: dH/dB = nu_vac,
    so along the bias the sleeve is vacuum to the small signal. Its share of L_p is below 1 % of the secant's closed
    form (measured on the stub with the legacy table: 9e-4), FD and the two ways hold, and Gamma of the ring, whose
    field side is the iron, equals the vacuum sleeve's (stub: 2.4e-3). A surface-loss weight with the secant misses
    Gamma by (mu_d/mu_s)^2, about 0.15."""
    mat = C.object_law()
    law = C.law_of(mat)
    g = C.SLEEVE_2D
    I0 = C.sleeve_I0(H_FAR)
    res = solve(C.sleeve(mat, I0=I0))
    vac = solve(C.sleeve(C.VACUUM, I0=I0))
    static_converged(res)
    pk = C.pickup(res)
    fd = _fd_sleeve(solve, mat, I0)
    cf_sec = ref.sleeve_increment(law, g["R"], g["rho_w"], g["rho_i"], I0=I0, model="secant")
    dL = pk["L_p_H"] - C.pickup(vac)["L_p_H"]
    print(f"dL {dL:.6e} secant cf {cf_sec:.6e}; Gamma {C.gamma(res, 'wire'):.6e} vac {C.gamma(vac, 'wire'):.6e}")
    assert abs(dL) < 0.01 * cf_sec
    assert pk["L_p_from_flux_H"] == pytest.approx(fd["L_H"], rel=TOL_FD)
    assert pk["L_p_H"] == pytest.approx(pk["L_p_from_flux_H"], rel=TOL_LP_TWO_WAYS)
    assert C.gamma(res, "wire") == pytest.approx(C.gamma(vac, "wire"), rel=TOL_SLEEVE_GAMMA_FAR)


@pytest.mark.parametrize("H_mid", SLEEVE_BIASES)
def test_sleeve_transverse_bias_is_secant(solve, H_mid):
    """The same sleeve biased by a toroidal winding around it: the small signal (poloidal) is transverse to
    the bias (toroidal) everywhere, so the default model is the secant operator: L_p and Gamma equal the "secant"
    model's to round-off; the sleeve's share against the straight-wire closed form with mu_s; Gamma against the
    vacuum sleeve's. A tangent applied isotropically (dH/dB in every direction) misses each by the ratio mu_s/mu_d."""
    law = C.law_of(C.object_law())
    res, vac = _sleeve_pair(solve, C.object_law(), parallel=False, H_mid=H_mid)
    sec, _ = _sleeve_pair(solve, C.object_law("secant"), parallel=False, H_mid=H_mid)
    g = C.SLEEVE_2D
    cf = ref.sleeve_increment(law, g["R"], g["rho_w"], g["rho_i"], NI=C.sleeve_NI(H_mid))
    dL = C.pickup(res)["L_p_H"] - C.pickup(vac)["L_p_H"]
    print(f"H {H_mid}: L_p {C.pickup(res)['L_p_H']:.12e} secant {C.pickup(sec)['L_p_H']:.12e}; dL {dL:.6e} cf "
          f"{cf:.6e}")
    assert C.pickup(res)["L_p_H"] == pytest.approx(C.pickup(sec)["L_p_H"], rel=TOL_SAME_OPERATOR)
    assert C.gamma(res, "wire") == pytest.approx(C.gamma(sec, "wire"), rel=TOL_SAME_OPERATOR)
    assert dL == pytest.approx(cf, rel=TOL_SLEEVE)
    assert C.gamma(res, "wire") == pytest.approx(C.gamma(vac, "wire"), rel=TOL_SLEEVE_GAMMA)


@pytest.mark.parametrize("material", ["knee", "table"])
def test_legacy_sleeve_keeps_the_secant(solve, material):
    """Legacy laws keep the secant in the pickup problem and in Gamma, also where the small signal is parallel to
    the bias: L_p differs from the finite-difference (tangent) reference by more than a third, and the transverse
    arrangement agrees with the straight-wire closed form with mu_s. Runs on the base tree."""
    mat = C.KNEE if material == "knee" else C.LEGACY_TABLE
    law = C.law_of(mat)
    g = C.SLEEVE_2D
    H_mid = 4000.0 if material == "knee" else 1000.0
    I0 = C.sleeve_I0(H_mid)
    res, vac = _sleeve_pair(solve, mat, parallel=True, H_mid=H_mid)
    fd = _fd_sleeve(solve, mat, I0)
    pk = C.pickup(res)
    print(f"{material}: L_p {pk['L_p_from_flux_H']:.10e} FD {fd['L_H']:.10e} ratio {pk['L_p_from_flux_H'] / fd['L_H']:.4f}")
    assert pk["L_p_from_flux_H"] > 1.3 * fd["L_H"]
    assert pk["L_p_H"] == pytest.approx(pk["L_p_from_flux_H"], rel=TOL_LP_TWO_WAYS)
    assert "small_signal" not in pk and UNMODELLED not in C.finding_codes(res)
    res_t, vac_t = _sleeve_pair(solve, mat, parallel=False, H_mid=H_mid)
    cf = ref.sleeve_increment(law, g["R"], g["rho_w"], g["rho_i"], NI=C.sleeve_NI(H_mid))
    dL = C.pickup(res_t)["L_p_H"] - C.pickup(vac_t)["L_p_H"]
    print(f"{material} transverse: dL {dL:.6e} cf {cf:.6e} rel {C.rel(dL, cf):.3e}; Gamma {C.gamma(res_t, 'wire'):.6e}"
          f" vac {C.gamma(vac_t, 'wire'):.6e}")
    assert dL == pytest.approx(cf, rel=TOL_SLEEVE)
    assert C.gamma(res_t, "wire") == pytest.approx(C.gamma(vac_t, "wire"), rel=TOL_SLEEVE_GAMMA)


@pytest.mark.parametrize("mu_r", [10.0, 300.0])
def test_sleeve_reference_on_the_linear_path(solve, mu_r):
    """The machinery of the sleeve tests on the linear path (runs on the base tree): (1) a linear sleeve's share of
    L_p against the straight-wire closed form (this measures the closed form's O((rho/R)^2) model error that
    TOL_SLEEVE allows); (2) Gamma against the vacuum sleeve's; (3) the finite-difference reference against L_p (a
    linear sleeve: the static tangent is the linear operator)."""
    mat = C.linear(mu_r)
    law = C.law_of(mat)
    g = C.SLEEVE_2D
    I0 = C.sleeve_I0(300.0)
    res, vac = _sleeve_pair(solve, mat, parallel=True, H_mid=300.0)
    cf = ref.sleeve_increment(law, g["R"], g["rho_w"], g["rho_i"], I0=I0)
    dL = C.pickup(res)["L_p_H"] - C.pickup(vac)["L_p_H"]
    fd = _fd_sleeve(solve, mat, I0)
    print(f"mu_r {mu_r}: dL {dL:.8e} cf {cf:.8e} rel {C.rel(dL, cf):.3e}; Gamma rel "
          f"{C.rel(C.gamma(res, 'wire'), C.gamma(vac, 'wire')):.3e}; FD rel {C.rel(fd['L_H'], C.pickup(res)['L_p_from_flux_H']):.2e}")
    assert dL == pytest.approx(cf, rel=TOL_SLEEVE)
    assert C.gamma(res, "wire") == pytest.approx(C.gamma(vac, "wire"), rel=TOL_SLEEVE_GAMMA)
    assert fd["L_H"] == pytest.approx(C.pickup(res)["L_p_from_flux_H"], rel=TOL_FD / 10)


# =============================================================================================== C. sphere
def _sphere_dL(solve, material, B0):
    res = solve(C.sphere(material, B0))
    vac = solve(C.sphere(C.VACUUM, B0))
    static_converged(res)
    return res, C.pickup(res)["L_p_H"] - C.pickup(vac)["L_p_H"]


def _linear_sphere_dL(solve, mu_r):
    """The same ring with a linear sphere and no bias (the background does not enter a linear pickup problem)."""
    res = solve(C.sphere(C.linear(mu_r), 0.0))
    vac = solve(C.sphere(C.VACUUM, 0.0))
    return C.pickup(res)["L_p_H"] - C.pickup(vac)["L_p_H"]


# object table: B0 = 0.67 T puts the interior near 1.98 T (H about 1e4 A/m: mu_d,r 3.4, mu_s,r 157, so the sphere's
# response (mu - 1)/(mu + 2) is 0.45 against 0.98); 1.5 T beyond the data (mu_d,r 1 beyond the blend, mu_s,r about
# 3.4). In the knee (mu_r of 1e3 and more) both responses are within 0.3 % of 1: no discrimination, not used.
SPHERE_BIASES = [0.67, 1.5]


# The superconducting pickup ring raises the bias at the sphere above the isolated sphere's closed form: at B0 0.67 T
# the discrete interior |B| is 1.985628 T against 1.983484 T (measured; without the ring the discrete bias converges to
# the closed form: 1.983366 T at order 2, 1.983484 T at order 3). Near saturation mu_d,r moves fast with |B|
# (d ln mu_d / d ln B about -70 here: 3.16 at the closed-form bias, 2.98 at the discrete one), so the reference
# permeabilities are the reference law's at the discrete bias at the sphere's centre, and the closed form is a premise
# (TOL_SPHERE_BIAS: twice the measured 1.1e-3).
TOL_SPHERE_BIAS = 2e-3


def _interior_bias(res) -> float:
    """|B| of the discrete static field at the sphere's centre."""
    S = res.sample([0.0], [0.0])
    return float(np.hypot(S["Br"][0], S["Bz"][0]))


@pytest.mark.parametrize("B0", SPHERE_BIASES)
def test_sphere_answers_a_parallel_signal_like_a_linear_sphere(solve, B0):
    """An iron sphere in a uniform bias at the centre of the pickup ring: the ring's field at the sphere is
    along the bias, so the sphere adds to L_p what a linear sphere of relative permeability mu_d,r (at the interior
    bias) adds; with "secant" what one of mu_s,r adds. Far beyond the data mu_d,r = 1: the sphere is invisible to the
    default model (|dL| below 1 % of the secant's)."""
    mat = C.object_law()
    cf = C.sphere_interior(mat, B0)
    res, dL = _sphere_dL(solve, mat, B0)
    B_in = _interior_bias(res)
    assert B_in == pytest.approx(cf["B_in_T"], rel=TOL_SPHERE_BIAS)  # premise: the closed form, to the ring's effect
    mu = ref.incremental_mu_r(C.law_of(mat), B_in)
    st = {"B_in_T": B_in, "mu_r_parallel": mu["parallel"], "mu_r_transverse": mu["transverse"]}
    _, dL_sec = _sphere_dL(solve, C.object_law("secant"), B0)
    ref_d = _linear_sphere_dL(solve, st["mu_r_parallel"])
    ref_s = _linear_sphere_dL(solve, st["mu_r_transverse"])
    print(f"B0 {B0}: B_in {st['B_in_T']:.6f} (closed form {cf['B_in_T']:.6f}) mu_d {st['mu_r_parallel']:.4g} mu_s "
          f"{st['mu_r_transverse']:.4g}; dL {dL:.6e} ref {ref_d:.6e}; secant {dL_sec:.6e} ref {ref_s:.6e}")
    assert dL_sec == pytest.approx(ref_s, rel=TOL_SPHERE)
    if abs(st["mu_r_parallel"] - 1.0) < 1e-9:
        assert abs(dL) < 0.01 * abs(dL_sec)
    else:
        assert dL == pytest.approx(ref_d, rel=TOL_SPHERE)


@pytest.mark.parametrize("B0", [0.3, 1.0])
def test_legacy_sphere_keeps_the_secant(solve, B0):
    """Legacy knee law: the sphere adds what a linear sphere of mu_s,r adds, below the knee (B0 0.3 T: linear,
    mu_s = mu_d = 1000) and far above it (1.0 T: B_in 2.332 T, mu_s,r 6.98, mu_d,r 1). Runs on the base tree; this
    measures TOL_SPHERE."""
    st = C.sphere_interior(C.KNEE, B0)
    res, dL = _sphere_dL(solve, C.KNEE, B0)
    ref_s = _linear_sphere_dL(solve, st["mu_r_transverse"])
    print(f"knee B0 {B0}: B_in {st['B_in_T']:.6f} dL {dL:.8e} linear sphere at mu_s,r {ref_s:.8e} rel "
          f"{C.rel(dL, ref_s):.3e}")
    assert dL == pytest.approx(ref_s, rel=TOL_SPHERE)
    assert "small_signal" not in C.pickup(res)


# =============================================================================================== D. finite differences
def _fd_ring(solve, make, delta):
    return C.fd_pickup(solve, make, 0.0, delta, lambda r: C.body_flux_2d(r, "ring"))


FD_CASES = {
    # (design builder at a static ring current, FD step in A: the ring's field at the iron about 1e-3 of the bias)
    "sphere_partly_saturated": (lambda m, cur: C.sphere(m, 0.67, ring_current=cur), 300.0),
    "sphere_saturated": (lambda m, cur: C.sphere(m, 1.5, ring_current=cur), 500.0),
    "core_mixed": (lambda m, cur: C.core(m, 0.5, ring_current=cur), 100.0),
}


@pytest.mark.parametrize("case", list(FD_CASES))
def test_pickup_is_the_derivative_of_the_static_solve(solve, case):
    """L_p (from the fluxoid) is the derivative of the ring's static flux in its static current, from
    static solves of the same design about the converged state (the static Newton tangent is the law's tangent; same
    mesh, same quadrature): for a sphere partly and far into saturation, and for a cylinder whose bias has every
    orientation relative to the ring's field (the full 2x2 tensor, off-diagonal terms included). L_p from the energy
    equals L_p from the fluxoid (the tensor's quadratic form). A secant operator along the bias, or a tangent that is
    not symmetric, misses."""
    make, delta = FD_CASES[case]
    mat = C.object_law()
    res = solve(make(mat, None))
    static_converged(res)
    fd = _fd_ring(solve, lambda cur: make(mat, cur), delta)
    pk = C.pickup(res)
    print(f"{case}: L_p {pk['L_p_from_flux_H']:.12e} FD {fd['L_H']:.12e} rel {C.rel(pk['L_p_from_flux_H'], fd['L_H']):.2e}"
          f" trunc {fd['truncation_estimate']:.1e}; two ways {C.rel(pk['L_p_H'], pk['L_p_from_flux_H']):.1e}")
    assert fd["truncation_estimate"] < TOL_FD_TRUNCATION, fd
    assert pk["L_p_from_flux_H"] == pytest.approx(fd["L_H"], rel=TOL_FD)
    assert pk["L_p_H"] == pytest.approx(pk["L_p_from_flux_H"], rel=TOL_LP_TWO_WAYS)


@pytest.mark.parametrize("material", ["linear", "knee", "table"])
def test_finite_difference_reference_on_the_base_tree(solve, material):
    """The finite-difference reference itself (runs on the base tree). Linear iron: FD equals L_p (the static
    operator is the pickup operator) to FD_LINEAR. Legacy laws in a saturated core: the truncation estimate is below
    1e-6 and FD differs from the legacy (secant) L_p by more than 10 % (the size of the error that the default
    model of object laws removes)."""
    mat = {"linear": C.linear(200.0), "knee": C.KNEE, "table": C.LEGACY_TABLE}[material]
    make, delta = FD_CASES["core_mixed"]
    res = solve(make(mat, None))
    fd = _fd_ring(solve, lambda cur: make(mat, cur), delta)
    pk = C.pickup(res)
    r = C.rel(pk["L_p_from_flux_H"], fd["L_H"])
    print(f"{material}: L_p {pk['L_p_from_flux_H']:.12e} FD {fd['L_H']:.12e} rel {r:.3e} trunc "
          f"{fd['truncation_estimate']:.2e}")
    assert fd["truncation_estimate"] < TOL_FD_TRUNCATION, fd
    if material == "linear":
        assert r < TOL_FD / 10
    else:
        assert r > 0.1


# =============================================================================================== E. zero bias, findings
def test_unbiased_iron_answers_with_its_initial_permeability(solve):
    """Iron that carries no static field: the small-signal permeability is the law's initial one, so L_p
    equals that of the same design with a linear material at the law's initial relative permeability (to one rounding
    per point). With an anhysteretic curve the solve carries law.small_signal_unmodelled (a coded warning, also in
    `warnings`): the anhysteretic slope at zero field exceeds the material's initial permeability most there. With a
    normal curve it does not."""
    law = C.law_of(C.object_law())
    mu_init = 1.0 / (MU0 * law.dHdB(0.0))
    res_n = solve(C.unbiased(C.object_law(curve="normal")))
    res_a = solve(C.unbiased(C.object_law(curve="anhysteretic")))
    lin = solve(C.unbiased(C.linear(mu_init)))
    print(f"mu_init {mu_init:.6g}: L_p {C.pickup(res_n)['L_p_H']:.12e} linear {C.pickup(lin)['L_p_H']:.12e}")
    assert C.pickup(res_n)["L_p_H"] == pytest.approx(C.pickup(lin)["L_p_H"], rel=1e-9)
    assert C.pickup(res_a)["L_p_H"] == pytest.approx(C.pickup(res_n)["L_p_H"], rel=TOL_SAME_OPERATOR)
    assert UNMODELLED not in C.finding_codes(res_n)
    f = [x for x in res_a.data["findings"] if x.get("code") == UNMODELLED]
    assert len(f) == 1, res_a.data.get("findings")
    assert f[0]["kind"] == "warning"
    assert f[0]["where"].startswith("/materials/fe"), f[0]
    det = f[0].get("details")
    det = json.loads(det) if isinstance(det, str) else det
    assert det["material"] == "fe" and det["curve"] == "anhysteretic", det
    assert any(w.startswith(UNMODELLED + ": ") for w in res_a.data["warnings"]), res_a.data["warnings"]


# the bias above which a normal or initial curve's slope is no longer the small-signal permeability: 1 % of the
# saturation polarization (the object table's continuation holds about 2 T)
SIGNIFICANT_BIAS_T = 0.02


@pytest.mark.parametrize("curve,B0,fires,bound", [
    ("unknown", 0.67, True, False), ("anhysteretic", 0.67, True, False), ("normal", 0.67, True, True),
    ("initial", 0.67, True, True), ("normal", 0.004, False, False), ("initial", 0.004, False, False),
    ("unknown", 0.004, True, False)])
def test_unmodelled_finding_at_bias(solve, curve, B0, fires, bound):
    """law.small_signal_unmodelled: at any bias for the curves that do not say what the small-signal permeability is
    (anhysteretic, unknown: the default); for a normal or initial curve, whose slope is the small-signal permeability
    at zero bias only and an upper bound on it under bias (a small signal follows a minor loop), when the static bias
    exceeds 1 % of the saturation polarization, with max_bias_T and the result marked as an upper bound (B0 0.67 T:
    1.99 T in the sphere; 0.004 T: about 0.012 T); never for a legacy law (test_legacy_*)."""
    res = solve(C.sphere(C.object_law(curve=curve), B0))
    f = [x for x in res.data.get("findings", []) if x.get("code") == UNMODELLED]
    assert (len(f) == 1) == fires, res.data.get("findings")
    bias = C.pickup(res)["small_signal"]["fe"]["max_bias_T"]
    assert (bias > SIGNIFICANT_BIAS_T) == (B0 > 0.1), bias
    if fires:
        det = f[0]["details"]
        assert det["max_bias_T"] == bias and det.get("upper_bound", False) == bound, det
        assert ("upper bound" in f[0]["error"]) == bound, f[0]["error"]


# the slope test of a normal or initial curve: law.small_signal_unmodelled also fires where the curve's slope at the
# largest bias differs from its initial permeability by more than this, whatever the bias
SLOPE_CHANGE_LIMIT = 0.05
# the engine's table law against its Python reference: the initial permeability (the C++ law test holds it to 1e-11),
# and the slope inside the rows, where the engine's resampled monotone cubic of M (within 1e-8 of M) moves dH/dB
# (measured 3.0e-7 and 3.7e-7 at 0.012 and 0.018 T)
TOL_LAW_REFERENCE = 1e-9
TOL_LAW_SLOPE_REFERENCE = 1e-5
# the table against Rayleigh's closed form it samples (a premise: interpolation error of the rows)
TOL_RAYLEIGH_ROWS = 0.03


@pytest.mark.parametrize("curve,B0,fires", [("initial", 0.004, True), ("normal", 0.006, True),
                                            ("initial", 1.0e-5, False)])
def test_unmodelled_finding_where_the_slope_leaves_the_initial_permeability(solve, curve, B0, fires):
    """The Rayleigh-like table of the round-2 review: biases of about 0.012 and 0.018 T are below 1 % of its saturation
    polarization, yet the curve's slope there (mu_i + 2 eta H, about 1000 and 1200) is five to six times its initial
    permeability (200), which is the reversible one. law.small_signal_unmodelled fires with reason "biased" on the slope
    test alone (criteria ["slope_change"]), marks the result as an upper bound and gives both permeabilities (those of
    the law's own slope, here compared with the Python reference of the table law). At a bias of about 3e-5 T the
    slope is within 5 % of mu_i and nothing fires."""
    mat = C.rayleigh_law(curve)
    res = solve(C.sphere(mat, B0))
    f = [x for x in res.data.get("findings", []) if x.get("code") == UNMODELLED]
    bias = C.pickup(res)["small_signal"]["fe"]["max_bias_T"]
    law = C.law_of(mat)
    mu_i, mu_d = 1.0 / (C.MU0 * law.dHdB(0.0)), 1.0 / (C.MU0 * law.dHdB(bias))
    print(f"Rayleigh {curve} B0 {B0}: max_bias_T {bias:.5g}, mu_i {mu_i:.1f}, mu_d {mu_d:.1f} "
          f"(Rayleigh {C.rayleigh_slope_mu_r(bias):.1f}): {[x['details'] for x in f]}")
    # premises: the table is Rayleigh's law at the bias, and the slope test alone decides
    assert mu_i == pytest.approx(C.RAYLEIGH_MU_I, rel=TOL_RAYLEIGH_ROWS)
    assert mu_d == pytest.approx(C.rayleigh_slope_mu_r(bias), rel=TOL_RAYLEIGH_ROWS)
    assert (abs(mu_d / mu_i - 1.0) > SLOPE_CHANGE_LIMIT) == fires
    assert (len(f) == 1) == fires, res.data.get("findings")
    if not fires:
        return
    det = f[0]["details"]
    assert det["reason"] == "biased" and det["criteria"] == ["slope_change"] and det["upper_bound"] is True, det
    assert det["max_bias_T"] == bias < det["bias_threshold_T"], det
    assert det["mu_r_initial"] == pytest.approx(mu_i, rel=TOL_LAW_REFERENCE), det
    assert det["mu_r_differential_at_max_bias"] == pytest.approx(mu_d, rel=TOL_LAW_SLOPE_REFERENCE), det
    assert det["slope_change"] == pytest.approx(abs(mu_d / mu_i - 1.0), rel=TOL_LAW_SLOPE_REFERENCE) and \
        det["slope_change_limit"] == SLOPE_CHANGE_LIMIT, det
    assert mu_d > 4.0 * mu_i and "upper bound" in f[0]["error"] and "initial permeability" in f[0]["error"], f[0]


# =============================================================================================== F. inductance matrix
def _flux_per_turn(res, w):
    return float(res.data["windings"][w]["flux_per_turn_Wb"])


def _fd_matrix(solve, make, NI, delta):
    names = ["w1", "w2"]
    M = np.zeros((2, 2))
    for j in range(2):
        f = {}
        for s in (-1.0, -0.5, 0.5, 1.0):
            cur = list(NI)
            cur[j] += s * delta
            r = solve(make(*cur))
            f[s] = [_flux_per_turn(r, n) for n in names]
        for i in range(2):
            L1 = (f[1.0][i] - f[-1.0][i]) / (2 * delta)
            L2 = (f[0.5][i] - f[-0.5][i]) / delta
            M[i, j] = (4 * L2 - L1) / 3
    return M


@pytest.mark.parametrize("B0", [0.0, 0.5])
def test_incremental_inductance_matrix_is_the_derivative_of_the_linkages(solve, B0):
    """Two windings around an iron cylinder: static.inductance.incremental_H_per_turn2[i][j] is the
    derivative of winding i's flux per turn (windings.<i>.flux_per_turn_Wb) in winding j's ampere-turns, from static
    solves (finite differences, same mesh); the matrix is symmetric (the tangent is). The apparent inductance of a
    winding is its flux per turn over its ampere-turns where it is the only source of its linkage: null, with a reason,
    when the other winding carries current too (the flux per turn holds the mutual terms), for a winding without
    current, and for every winding with a background (the linkage is not zero at zero current)."""
    NI = [3000.0, 1500.0]
    make = lambda a, b: C.solenoid(C.object_law(), a, b, B0=B0)  # noqa: E731
    res = solve(make(*NI))
    static_converged(res)
    ind = res.data["static"]["inductance"]
    assert ind["windings"] == ["w1", "w2"]
    L = np.asarray(ind["incremental_H_per_turn2"], float)
    M = _fd_matrix(solve, make, NI, 1e-3 * NI[0])
    print(f"B0 {B0}: L {L.tolist()} FD {M.tolist()}")
    assert abs(L[0, 1] - L[1, 0]) <= 1e-10 * abs(L[0, 1])
    assert C.np_rel(L, M) < TOL_FD
    if B0 == 0.0:
        assert ind["apparent_H_per_turn2"] == [None, None], ind
        assert all("carries current too" in r for r in ind["apparent_null_reasons"]), ind
        # w1 alone, driven into saturation (2e4 A-turns: 2.03 T in the core; at 3000 the core is nearly linear and
        # the incremental and apparent inductances agree to 5e-4)
        NI1 = 2.0e4
        one = solve(make(NI1, 0.0))
        ind1 = one.data["static"]["inductance"]
        app = ind1["apparent_H_per_turn2"]
        assert app[0] == pytest.approx(_flux_per_turn(one, "w1") / NI1, rel=1e-12)
        assert app[1] is None and "no current" in ind1["apparent_null_reasons"][1], ind1
        # premise: the core is in its nonlinear range (the incremental self-inductance is below the apparent one;
        # measured ratio 0.48)
        assert ind1["incremental_H_per_turn2"][0][0] < 0.8 * app[0]
    else:
        assert ind["apparent_H_per_turn2"] is None and "background" in ind["apparent_null_reason"], ind


def _with_ring(doc: dict, variant: str) -> dict:
    """The solenoid with a superconducting ring outside its windings (its static state: zero net current, a fixed
    flux or a net current), or with w2 in a persistent circuit."""
    d = copy.deepcopy(doc)
    if variant == "persistent":
        d["circuits"] = [{"name": "c2", "type": "persistent", "flux_linkage": 0.0}]
        w2 = d["windings"][1]
        w2.pop("ampere_turns")
        w2.update({"circuit": "c2", "turns": 100})
        return d
    d["materials"]["sc"] = {"kind": "superconductor"}
    d["regions"].append({"name": "ring", "shape": {"rect": {"r": [0.07, 0.075], "z": [-0.03, 0.03]}}, "material": "sc",
                         "mesh_size": 0.003, "surface_size": 0.003})
    if variant == "flux":
        d["superconductors"] = [{"body": "ring", "azimuthal": {"flux": 2e-4}}]
    elif variant == "current":
        d["superconductors"] = [{"body": "ring", "azimuthal": {"net_current": 500.0}}]
    return d


@pytest.mark.parametrize("variant", ["ring_zero_current", "flux", "current", "persistent"])
def test_incremental_inductance_under_the_static_constraints(solve, variant):
    """The incremental problem holds every static constraint: a superconducting ring keeps its net current or its
    fixed flux, a persistent circuit its linkage (its winding is not a current-driven winding and is not listed).
    Reference: finite differences of the windings' flux per turn. The apparent inductances are null, with the reason,
    when the ring has trapped flux or a net current."""
    NI = [3000.0, 1500.0]
    make = lambda a, b: _with_ring(C.solenoid(C.object_law(), a, b), variant)  # noqa: E731
    res = solve(make(*NI))
    static_converged(res)
    ind = res.data["static"]["inductance"]
    names = ind["windings"]
    assert names == (["w1"] if variant == "persistent" else ["w1", "w2"]), names
    L = np.asarray(ind["incremental_H_per_turn2"], float)
    delta = 1e-3 * NI[0]
    M = np.zeros_like(L)
    for jj, j in enumerate(range(len(names))):
        f = {}
        for sgn in (-1.0, -0.5, 0.5, 1.0):
            cur = list(NI)
            cur[j] += sgn * delta
            r = solve(make(*cur))
            f[sgn] = [_flux_per_turn(r, n) for n in names]
        for i in range(len(names)):
            L1 = (f[1.0][i] - f[-1.0][i]) / (2 * delta)
            L2 = (f[0.5][i] - f[-0.5][i]) / delta
            M[i, jj] = (4 * L2 - L1) / 3
    print(f"{variant}: L {L.tolist()} FD {M.tolist()} rel {C.np_rel(L, M):.2e}; apparent {ind['apparent_H_per_turn2']}")
    assert C.np_rel(L, M) < TOL_FD
    if variant in ("flux", "current"):
        assert ind["apparent_H_per_turn2"] is None and "trapped flux or a net current" in ind["apparent_null_reason"]
    elif variant == "persistent":
        assert ind["apparent_H_per_turn2"][0] == pytest.approx(_flux_per_turn(res, "w1") / NI[0], rel=1e-12)
    else:
        assert ind["apparent_H_per_turn2"] == [None, None]


def test_apparent_inductance_after_a_static_solve_that_did_not_converge(solve):
    """A static solve that stopped before converging (the iteration cap at one Newton step) has its state at a
    reduced or unconverged drive: the apparent inductances are null, with the reason; the results are marked."""
    doc = C.solenoid(C.object_law(), 3.0e4, 0.0)
    doc["solver"] = {"static": {"max_iterations": 1}}
    res = solve(doc)
    assert res.data.get("status") == "not_converged", res.data.get("status")
    ind = res.data["static"]["inductance"]
    assert ind["apparent_H_per_turn2"] is None and "did not converge" in ind["apparent_null_reason"], ind


# =============================================================================================== G. reversible data


# reversible data agree along and across the field at zero bias (an isotropic material has no direction there): the
# tables share this value at B = 0
REV_ZERO_BIAS = 1000.0


def _reversible(par: float, tr: float) -> dict:
    """Real data independent of frequency and, from 1 mT on (below every bias of these tests), of the bias: any
    interpolation in f and B gives these values there."""
    tab = lambda v: {"f_Hz": [1e3, 1e6], "B_T": [0.0, 1e-3, 3.0], "re": [[REV_ZERO_BIAS, v, v]] * 2,  # noqa: E731
                     "im": [[0.0, 0.0, 0.0]] * 2}
    return C.object_law("reversible", mu_r_parallel=tab(par), mu_r_transverse=tab(tr))


def test_reversible_data_along_and_across_the_bias(solve):
    """Constant reversible data, mu_r 800 along the bias and 2500 across it. In the ring core the
    small signal is parallel to the bias everywhere, so L_p equals that of a linear core of mu_r 800 on the same mesh;
    in the transversely biased sleeve it equals that of a linear sleeve of mu_r 2500. Swapping the two tables (the
    parallel data applied across) misses by the ratio. The values are those of Rayleigh's law, whose reversible
    permeability at any point of the initial curve is the initial permeability mu_i (tests/reference, the identities
    asserted in tests/test_small_signal_reference.py), against the differential mu_i + 2 eta H of the initial curve."""
    NI = C.ring_core_NI(300.0)
    rev = solve(C.ring_core(_reversible(800.0, 2500.0), NI))
    lin = solve(C.ring_core(C.linear(800.0), NI))
    assert C.pickup(rev)["L_p_H"] == pytest.approx(C.pickup(lin)["L_p_H"], rel=1e-10)
    NI_s = C.sleeve_NI(300.0)
    rev_s = solve(C.sleeve(_reversible(800.0, 2500.0), NI=NI_s))
    lin_s = solve(C.sleeve(C.linear(2500.0), NI=NI_s))
    assert C.pickup(rev_s)["L_p_H"] == pytest.approx(C.pickup(lin_s)["L_p_H"], rel=1e-10)
    assert C.gamma(rev_s, "wire") == pytest.approx(C.gamma(lin_s, "wire"), rel=1e-10)
    assert UNMODELLED not in C.finding_codes(solve(C.sphere(_reversible(800.0, 2500.0), 0.67)))


LIMITS = "law.reversible_data_limits"


def _reversible_table(par: float, tr: float, *, im_frac: float = 0.0, B_last: float = 3.0) -> dict:
    """As _reversible, with an imaginary part im_frac x re in every entry and the last column at B_last."""
    def tab(v):
        re = [REV_ZERO_BIAS, v, v]
        return {"f_Hz": [1e3, 1e6], "B_T": [0.0, 1e-3, B_last], "re": [re] * 2, "im": [[im_frac * x for x in re]] * 2}
    return C.object_law("reversible", mu_r_parallel=tab(par), mu_r_transverse=tab(tr))


@pytest.mark.parametrize("case", ["clean", "lossy", "beyond"])
def test_reversible_data_report_and_limits(solve, case):
    """pickup.small_signal reports, for reversible data, the frequency of the row the quasi-static problem reads (the
    lowest of each table), that row's largest |im/re| and the last column; law.reversible_data_limits warns when the
    row is lossy (|im/re| > 0.1: the quasi-static problem takes its real part only) or when the static bias exceeds
    the last column (the values are held beyond it). The ring core at 300 A/m: |B| 1.2 to 1.4 T in the core."""
    mat = {"clean": _reversible_table(800.0, 2500.0), "lossy": _reversible_table(800.0, 2500.0, im_frac=0.2),
           "beyond": _reversible_table(800.0, 2500.0, B_last=0.5)}[case]
    res = solve(C.ring_core(mat, C.ring_core_NI(300.0)))
    rep = C.pickup(res)["small_signal"]["fe"]
    assert rep["model"] == "reversible" and rep["f_Hz_read"] == {"mu_r_parallel": 1e3, "mu_r_transverse": 1e3}, rep
    assert rep["max_im_over_re"] == pytest.approx(0.2 if case == "lossy" else 0.0, abs=1e-15), rep
    f = [x for x in res.data.get("findings", []) if x.get("code") == LIMITS]
    print(f"{case}: {rep}; findings {[x['details']['reason'] for x in f]}")
    if case == "clean":
        assert not f and UNMODELLED not in C.finding_codes(res), res.data.get("findings")
        return
    assert len(f) == 1 and f[0]["details"]["reason"] == {"lossy": "lossy_row", "beyond": "beyond_columns"}[case], f
    assert f[0]["where"] == "/materials/fe/bh/small_signal", f[0]
    if case == "beyond":
        assert f[0]["details"]["max_bias_T"] > 0.5 == f[0]["details"]["B_last_column_T"], f[0]["details"]
    assert any(w.startswith(LIMITS + ": ") for w in res.data["warnings"]), res.data["warnings"]


def test_mutual_terms_with_iron_in_both_static_fields(solve):
    """Iron in the toroidal field of a poloidal winding and the poloidal field of an azimuthal winding: the static
    model follows the poloidal field only (with its warning), so the mutual terms between the two kinds of winding are
    not defined: null in static.inductance, with incremental_null_reason; the diagonal terms are reported."""
    doc = C.toroid(C.object_law(), C.ring_core_NI(300.0))
    doc["regions"].append({"name": "coil", "shape": {"rect": {"r": [0.15, 0.16], "z": [-0.05, 0.05]}},
                           "material": "winding", "mesh_size": 0.004})
    doc["windings"].append({"name": "coil", "region": "coil", "type": "azimuthal", "ampere_turns": 2000.0})
    res = solve(doc)
    assert any("both poloidal and toroidal static fields" in w for w in res.data["warnings"]), res.data["warnings"]
    ind = res.data["static"]["inductance"]
    L = ind["incremental_H_per_turn2"]
    print(f"both fields: {ind}")
    assert ind["windings"] == ["bias", "coil"] and L[0][1] is None and L[1][0] is None, ind
    assert L[0][0] > 0 and L[1][1] > 0 and "poloidal field only" in ind["incremental_null_reason"], ind


def test_pickup_data_uncertainty(solve):
    """The law report's spread s of the differential permeability (two interpolants of the table) bounds its relative
    uncertainty along the static field; to first order L_p carries (1/I^2) int (e.B_pick)^2 s nu_d dV
    (pickup.L_p_data_uncertainty_H). In the ring core the port's signal is along the bias with H = 1/(2 pi r) per
    ampere, so the bound is s (h/2pi) int mu_d dr/r over the core: the reference law's closed form. The secant
    model and a signal transverse to the bias carry none; Gamma's bound on the block over the core is positive and
    below 2 s Gamma (the faces with vacuum on their field side carry none)."""
    from axionmultiphysics import _core
    law = C.law_of(C.object_law())
    r0, r1 = C.RING_CORE["r"]
    h = C.RING_CORE["z"][1] - C.RING_CORE["z"][0]
    NI = C.ring_core_NI(300.0)
    doc = C.ring_core(C.object_law(), NI)
    s = json.loads(_core.resolve(json.dumps(doc)))["materials"]["fe"]["bh"]["mu_r_differential_spread"]
    cf = ref.ring_core_increment(law, NI, r0, r1, h)["differential"] + h / (2 * np.pi) * MU0 * np.log(r1 / r0)
    res = solve(doc)
    u = C.pickup(res)["L_p_data_uncertainty_H"]
    g = res.data["pickup"]["losses"]["surfaces"]["block"]
    print(f"spread {s:.4e}: L_p_data_uncertainty {u:.6e} reference {s * cf:.6e} rel {C.rel(u, s * cf):.2e}; Gamma "
          f"{g['Gamma']:.6e} uncertainty {g['Gamma_data_uncertainty']:.4e}")
    assert s > 0
    assert u == pytest.approx(s * cf, rel=TOL_RING_CORE)
    assert 0 < g["Gamma_data_uncertainty"] <= 2 * s * g["Gamma"]
    sec = solve(C.ring_core(C.object_law("secant"), NI))
    assert C.pickup(sec)["L_p_data_uncertainty_H"] == 0.0
    assert sec.data["pickup"]["losses"]["surfaces"]["block"]["Gamma_data_uncertainty"] == 0.0
    tr = solve(C.ring_core(C.object_law(), 0.0, B0=0.2))  # the port's signal transverse to a poloidal bias
    assert C.pickup(tr)["L_p_data_uncertainty_H"] == 0.0


# A copper triangle embedded in a saturated iron block (B0 1.5 T: mu_s,r about 3, mu_d,r about 1): two of its faces
# are at 45 degrees to the bias. The copper is transparent to the static field and a perfect conductor for the pickup.
NOTCH = [(0.07, 0.0), (0.09, 0.0), (0.08, 0.01)]


def _notch(material: dict, B0: float) -> dict:
    return {"schema": C.SCHEMA, "name": "small_signal_notch",
            "description": "a copper triangle in an iron block in a uniform axial bias, with a pickup ring",
            "materials": {"fe": copy.deepcopy(material)},
            "regions": [{"name": "block", "shape": {"rect": {"r": [0.05, 0.11], "z": [-0.04, 0.04]}}, "material": "fe",
                         "mesh_size": 0.002, "surface_size": 0.001},
                        {"name": "notch", "shape": {"polygon": {"points": [list(p) for p in NOTCH]}},
                         "material": "copper", "mesh_size": 0.001, "surface_size": 0.001},
                        {"name": "ring", "shape": {"rect": {"r": [0.15, 0.155], "z": [-0.005, 0.005]}},
                         "material": "nb", "mesh_size": 0.0025}],
            "background": {"type": "uniform", "Bz": float(B0)},
            "pickup": {"type": "azimuthal", "conductor": "ring"}, "mesh": C._mesh2d(surface=0.005, radius=0.5)}


def _wall_integrals(res, law, n_per_face=400):
    """int |H_t|^2 and int |H|^2 (2 pi r dl) over the triangle's faces, H = K B_pick per ampere with the reference
    tangent K at the sampled static field, sampled just inside the iron (Gauss-Legendre nodes on each face)."""
    xg, wg = np.polynomial.legendre.leggauss(n_per_face)
    cen = np.mean(np.asarray(NOTCH), axis=0)
    tot_t = tot = 0.0
    for k in range(3):
        a, b = np.asarray(NOTCH[k]), np.asarray(NOTCH[(k + 1) % 3])
        t = b - a
        length = float(np.linalg.norm(t))
        n = np.array([t[1], -t[0]]) / length
        if np.dot(n, 0.5 * (a + b) - cen) < 0:
            n = -n  # out of the copper, into the iron
        pts = 0.5 * (a + b)[None, :] + 0.5 * xg[:, None] * t[None, :] + 1e-7 * n[None, :]
        S = res.sample(pts[:, 0], pts[:, 1])
        for i in range(n_per_face):
            K = ref.tangent(law, [S["Br"][i], 0.0, S["Bz"][i]])
            H = K @ np.array([S["pickup_Br"][i], 0.0, S["pickup_Bz"][i]])
            h2 = float(H @ H)
            hn = H[0] * n[0] + H[2] * n[1]
            dA = 2 * np.pi * pts[i, 0] * 0.5 * length * wg[i]
            tot += h2 * dA
            tot_t += (h2 - hn * hn) * dA
    return tot_t, tot


def test_gamma_takes_the_tangential_field_on_a_wall_oblique_to_the_bias(solve):
    """With the anisotropic tensor H = K B_pick has a normal component (nu_d - nu_s)(e.B_pick)(e.n) where the static
    field is oblique to a conductor's wall; the wall loss is set by the tangential H only. Gamma of the copper
    triangle equals the integral of |H_t|^2 over its faces from fields sampled just inside the iron with the reference
    law's tangent (TOL_GAMMA_OBLIQUE), and the normal part it leaves out is a sizeable share of |H|^2 (premise)."""
    mat = C.object_law()
    res = solve(_notch(mat, 1.5))
    static_converged(res)
    ref_t, ref_full = _wall_integrals(res, C.law_of(mat))
    g = C.gamma(res, "notch")
    print(f"notch: Gamma {g:.8e} reference |H_t|^2 {ref_t:.8e} rel {C.rel(g, ref_t):.2e}; |H|^2 {ref_full:.8e} "
          f"(normal share {1 - ref_t / ref_full:.3e})")
    assert ref_full > 1.05 * ref_t  # premise: the projection matters here
    assert g == pytest.approx(ref_t, rel=TOL_GAMMA_OBLIQUE)


# =============================================================================================== H. the other law kinds
@pytest.mark.parametrize("kind", list(C.LAW_KINDS))
def test_pickup_is_the_derivative_of_the_static_solve_for_every_law_kind(solve, kind):
    """The differential model is the tangent of whatever law the material has: for one law of each class of the other
    object kinds, L_p of the biased sphere (0.67 T) equals finite differences of the ring's static flux in its static
    current, and L_p from the energy equals L_p from the fluxoid."""
    make = lambda m, cur: C.sphere(m, 0.67, ring_current=cur)  # noqa: E731
    mat = C.kind_law(kind)
    res = solve(make(mat, None))
    static_converged(res)
    fd = _fd_ring(solve, lambda cur: make(mat, cur), 300.0)
    pk = C.pickup(res)
    print(f"{kind}: L_p {pk['L_p_from_flux_H']:.12e} FD {fd['L_H']:.12e} rel {C.rel(pk['L_p_from_flux_H'], fd['L_H']):.2e} "
          f"trunc {fd['truncation_estimate']:.1e}; two ways {C.rel(pk['L_p_H'], pk['L_p_from_flux_H']):.1e}; "
          f"bias {pk['small_signal']['fe']['max_bias_T']:.4f}")
    assert fd["truncation_estimate"] < TOL_FD_TRUNCATION, fd
    assert pk["L_p_from_flux_H"] == pytest.approx(fd["L_H"], rel=TOL_FD)
    assert pk["L_p_H"] == pytest.approx(pk["L_p_from_flux_H"], rel=TOL_LP_TWO_WAYS)


@pytest.mark.parametrize("kind,member_curves,B0,reason", [
    ("froehlich_kennelly", None, 0.67, "biased"), ("froehlich_kennelly", None, 0.004, None),
    ("brauer", None, 0.67, "biased"), ("smooth_knee", None, 0.67, "biased"), ("expression", None, 0.67, "biased"),
    ("temperature", None, 0.67, "biased"), ("temperature", None, 0.004, None),
    ("temperature", ["normal", "anhysteretic"], 0.004, "mixed"), ("effective", None, 0.004, "effective")])
def test_unmodelled_finding_for_every_law_kind(solve, kind, member_curves, B0, reason):
    """law.small_signal_unmodelled with normal curves for the other kinds: under a static bias above 1 % of the law's
    saturation polarization (the law report's J_saturation_T, defined for every kind) it fires with reason "biased";
    at a small bias it does not. A temperature family takes its members' common curve kind and fires with reason
    "mixed" when they differ; an effective (amplitude) curve always fires, at any bias, with reason "effective"."""
    from axionmultiphysics import _core
    doc = C.sphere(C.kind_law(kind, member_curves=member_curves), B0)
    Js = json.loads(_core.resolve(json.dumps(doc)))["materials"]["fe"]["bh"].get("J_saturation_T")
    res = solve(doc)
    f = [x for x in res.data.get("findings", []) if x.get("code") == UNMODELLED]
    bias = C.pickup(res)["small_signal"]["fe"]["max_bias_T"]
    print(f"{kind} {member_curves} B0 {B0}: J_saturation_T {Js}, max_bias_T {bias:.4f}: "
          f"{[x['details'].get('reason') for x in f]}")
    if reason is None:
        assert not f and bias < 0.01 * Js, (bias, Js, f)
        return
    assert len(f) == 1 and f[0]["details"]["reason"] == reason, f
    if reason == "biased":
        assert f[0]["details"]["bias_threshold_T"] == pytest.approx(0.01 * Js, rel=1e-12) and bias > 0.01 * Js, f
    if reason == "effective":
        assert "not a small-signal permeability" in f[0]["error"], f[0]["error"]
