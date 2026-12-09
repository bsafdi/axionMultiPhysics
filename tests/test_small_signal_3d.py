"""Small-signal models of the pickup problem and the inductances of designs with nonlinear iron, 3D engine.

The same contract as tests/test_small_signal_axi.py (read its docstring): for an object law the pickup operator is the
law's tangent dH/dB at the static total field (a 3x3 tensor per point: differential along the bias, secant across),
"secant" selects nu(|B|) I, legacy string laws keep the secant with no new output; the surface-loss weights use the
pickup solve's operator; static.inductance holds the incremental inductance matrix (and the apparent inductances
without a background).

References: finite differences of static solves of the same design (the static Newton tangent is the law's tangent;
same mesh, quadrature and gauge mass); the linear path on the same mesh (a sphere answering a parallel signal like a
linear sphere of mu_d,r); the vacuum sleeve on the same mesh (Gamma); the axisymmetric engine on the same design (dL).
Needs the MPI build. Most tests solve several 3D designs (AXMP_SLOW=1); ranks from AXMP_TEST_RANKS (default 1).
Tolerances: next to each constant, from measurements where a legacy or linear analogue runs, or on the object law.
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
pytestmark = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")
SLOW = pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="several 3D solves; set AXMP_SLOW=1")
RANKS = int(os.environ.get("AXMP_TEST_RANKS", "1"))
UNMODELLED = "law.small_signal_unmodelled"

# Finite differences against the pickup problem: the static solve stops at a relative residual of about 1e-10 and the
# perturbing field is 1e-3 of the bias, so the FD carries about 1e-7 of Newton error; measured on the base tree: the
# linear path 2.5e-14, the legacy knee's truncation estimate 3.9e-6 (its kink at B_sat; asserted below 1e-5); the
# secant misses by 0.85 on the cylinder and by 5e-4 to 1e-3 of L_p on the spheres.
TOL_FD_3D = 1e-4
# L_p from the energy and the fluxoid: one operator (the existing test uses 1e-6; measured 2.0e-9 linear, 1.7e-9 with the
# legacy secant on the cylinder).
TOL_LP_TWO_WAYS = 1e-6
# Transverse arrangement in 3D: the discrete bias of a toroidal winding has poloidal components of the order of the
# discretization error, so the default (tangent) and the secant operators differ slightly; measured angle on the base
# tree TRANSVERSE_ANGLE_3D; tolerance 3 x sin^2(angle) x (mu_s/mu_d - 1), ceiling 1e-2.
TOL_TRANSVERSE_3D = 1e-2
# Gamma of the far-saturated parallel sleeve against the vacuum sleeve on the same 3D mesh (the discretization largely
# cancels; 3D against the axisymmetric engine does not: on these order-1 meshes Gamma differs by 32 % even for a vacuum
# sleeve with square cross-sections, measured on the base tree). Measured on the stub (legacy table at the same bias):
# 4.7e-3, and the sleeve's share 1.6e-2 of the secant's (asserted below 5e-2); 10x.
TOL_SLEEVE_GAMMA_FAR_3D = 0.05
# A biased sphere against the linear sphere at the incremental permeability, same mesh: measured for the legacy knee
# (secant) on the base tree: 4.4e-2 (the discretized bias in a coarse order-1 sphere is not uniform); tolerance 0.1.
# The models differ by a factor 2 at 0.67 T.
TOL_SPHERE_3D = 0.1
# dL of the sphere, 3D against the axisymmetric engine: measured 4.6e-2 (legacy knee, base tree); tolerance 0.1.
TOL_2D3D = 0.1
# Near saturation mu_d,r moves fast with |B| (d ln mu_d / d ln B about -63 at B0 0.67 T), so dL needs a resolved bias:
# order-1 elements leave a bias several percent low (1.8795 T at the centre against the axisymmetric engine's
# 1.9856 T, mu_d,r 37.7 against 2.98; dL 2.1x the converged value). The sphere test therefore runs at order 2 with
# SPHERE_H_3D in the sphere; its reference permeabilities are the reference law's at this engine's discrete bias at the
# centre, the closed form is a premise, and the two engines are compared with each other at that resolution.
# Measured at order 2, h 5 mm (lr8, 4 ranks): B0 0.67 T: centre bias 1.984398 T (2D 1.985628, closed form 1.983484),
# mu_d,r 3.08; dL against the linear sphere at that mu_d,r 2.8e-3 (the secant misses it by 1.39), against the
# axisymmetric engine 3.2e-2; B0 1.5 T: bias 7.3e-4 from the closed form, the secant against the linear sphere at
# mu_s,r 4.5e-5. Tolerances about 3x the measured values.
SPHERE_ORDER_3D, SPHERE_H_3D = 2, 0.005
TOL_SPHERE_BIAS_3D = 2e-3
TOL_SPHERE_3D_SAMPLED = 1e-2
TOL_SPHERE_2D3D = 0.1

_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("small_signal_3d")

    def run(doc: dict):
        key = json.dumps(doc, sort_keys=True)
        if key not in _SOLVED:
            kw = {"mpi_ranks": RANKS} if doc.get("symmetry") == "3d" else {}
            _SOLVED[key] = axmp.Design(copy.deepcopy(doc)).solve(root / f"s{len(_SOLVED)}", verbose=0, **kw)
        return _SOLVED[key]

    return run


def converged(res):
    nl = res.data["static"].get("nonlinear")
    if nl is not None:
        assert nl.get("converged", True), nl


def fd_ring(solve, make, delta, body="ring", I_static=0.0):
    return C.fd_pickup(solve, make, I_static, delta, lambda r: C.body_fluxoid_3d(r, body))


# ------------------------------------------------------------------------------------------- finite differences
FD_CASES = {
    "sphere_partly_saturated": (lambda m, cur: C.sphere(m, 0.67, three_d=True, ring_current=cur), 300.0),
    "sphere_saturated": (lambda m, cur: C.sphere(m, 1.5, three_d=True, ring_current=cur), 500.0),
    "core_mixed": (lambda m, cur: C.core(m, 0.5, three_d=True, ring_current=cur), 100.0),
}


def test_pickup_is_the_derivative_of_the_static_solve_fast(solve):
    """The iron cylinder in 0.5 T (a bias of every orientation relative to the ring's field; the legacy
    secant misses by 0.8 here): L_p from the fluxoid equals finite differences of the ring's static fluxoid in its
    static current (five 3D solves)."""
    _check_fd(solve, "core_mixed")


@SLOW
@pytest.mark.parametrize("case", ["sphere_partly_saturated", "sphere_saturated"])
def test_pickup_is_the_derivative_of_the_static_solve(solve, case):
    """As the fast test, for a sphere partly and far into saturation (mu_d,r 3.4 and 1 against mu_s,r 157
    and 3.4; the sphere's share of L_p is about 1e-3, so the secant misses by 5e-4 to 1e-3 of L_p, ten times the
    tolerance). A secant operator along the bias, an isotropic tangent or a tangent that is not symmetric misses."""
    _check_fd(solve, case)


def _check_fd(solve, case):
    make, delta = FD_CASES[case]
    mat = C.object_law()
    res = solve(make(mat, None))
    converged(res)
    fd = fd_ring(solve, lambda cur: make(mat, cur), delta)
    pk = C.pickup(res)
    print(f"{case}: L_p {pk['L_p_from_flux_H']:.12e} FD {fd['L_H']:.12e} rel {C.rel(pk['L_p_from_flux_H'], fd['L_H']):.2e}"
          f" trunc {fd['truncation_estimate']:.1e} two ways {C.rel(pk['L_p_H'], pk['L_p_from_flux_H']):.1e}")
    assert fd["truncation_estimate"] < 1e-5, fd
    assert pk["L_p_from_flux_H"] == pytest.approx(fd["L_H"], rel=TOL_FD_3D)
    assert pk["L_p_H"] == pytest.approx(pk["L_p_from_flux_H"], rel=TOL_LP_TWO_WAYS)


@SLOW
@pytest.mark.parametrize("material", ["linear", "knee"])
def test_finite_difference_reference_on_the_base_tree(solve, material):
    """The finite-difference machinery in 3D (runs on the base tree): with linear iron FD equals L_p (it measures
    TOL_FD_3D); with the legacy knee law in a saturated core FD differs from the legacy (secant) L_p by more than 10 %."""
    mat = C.linear(200.0) if material == "linear" else C.KNEE
    make, delta = FD_CASES["core_mixed"]
    res = solve(make(mat, None))
    fd = fd_ring(solve, lambda cur: make(mat, cur), delta)
    pk = C.pickup(res)
    r = C.rel(pk["L_p_from_flux_H"], fd["L_H"])
    print(f"{material}: L_p {pk['L_p_from_flux_H']:.12e} FD {fd['L_H']:.12e} rel {r:.3e} trunc "
          f"{fd['truncation_estimate']:.2e} two ways {C.rel(pk['L_p_H'], pk['L_p_from_flux_H']):.1e}")
    assert fd["truncation_estimate"] < 1e-5, fd
    if material == "linear":
        assert r < TOL_FD_3D / 10
    else:
        assert r > 0.1
    assert "small_signal" not in pk


# ------------------------------------------------------------------------------------------- sleeve
H_SLEEVE = 300.0  # A/m at the middle of the sleeve: the object table's knee (mu_d,r 1.2e3, mu_s,r 3.5e3)


@SLOW
def test_sleeve_transverse_bias_is_secant_3d(solve):
    """A ring in a coaxial iron sleeve biased by a toroidal (poloidal-current) winding: the small signal
    is transverse to the bias. FD of the ring's static fluxoid equals L_p; the default model and "secant" agree to
    the discrete bias's deviation from toroidal. (Gamma is not asserted here: the transverse component of the tangent
    is the secant that the base tree already uses; the parallel test checks Gamma's tensor.)"""
    g = C.SLEEVE_3D
    NI = C.sleeve_NI(H_SLEEVE, g)
    mat = C.object_law()
    res = solve(C.sleeve(mat, NI=NI, three_d=True))
    sec = solve(C.sleeve(C.object_law("secant"), NI=NI, three_d=True))
    converged(res)
    # the ring's field at the middle of the sleeve is 1 % of the bias there (the flux is odd in the ring's current
    # about zero, so the central difference's truncation is the bias's relative change squared, 1e-4, and Richardson's
    # extrapolation removes it)
    delta = 1e-2 * H_SLEEVE * 2 * np.pi * 0.5 * (g["rho_w"] + g["rho_i"])
    fd = fd_ring(solve, lambda cur: C.sleeve(mat, NI=NI, three_d=True, wire_current=cur), delta, body="wire")
    pk = C.pickup(res)
    print(f"L_p {pk['L_p_from_flux_H']:.10e} FD {fd['L_H']:.10e} secant {C.pickup(sec)['L_p_from_flux_H']:.10e}")
    assert pk["L_p_from_flux_H"] == pytest.approx(fd["L_H"], rel=TOL_FD_3D)
    assert pk["L_p_from_flux_H"] == pytest.approx(C.pickup(sec)["L_p_from_flux_H"], rel=TOL_TRANSVERSE_3D)


@SLOW
def test_sleeve_parallel_bias_is_incremental_3d(solve):
    """The sleeve biased by the ring's own static current far beyond the law's data (dH/dB = nu_vac in the
    whole sleeve): FD equals L_p; the sleeve adds below 5 % of what the secant would; Gamma of the ring equals the
    vacuum sleeve's on the same mesh (a surface-loss weight with the secant misses by (mu_d/mu_s)^2, about 0.15). At a bias where the
    tangent is strongly anisotropic the straight-wire picture fails (see the axisymmetric test's docstring); FD alone
    is asserted there, in the axisymmetric engine.

    Workaround: the object-law designs start the static Newton from the transparent guess, because the 3D Newton's
    residual reference ignores a superconductor's prescribed net current (below). Return to the default start once
    that reference includes it."""
    g = C.SLEEVE_3D
    I0 = C.sleeve_I0(1.0e6, g)
    mat = C.object_law()

    def transparent(doc):
        # The static Newton starts from the transparent guess (iron at mu0): the 3D Newton's residual reference is the
        # winding and background load, zero here (the ring's prescribed net current drives the design), so its relative
        # residual is |R| / 1e-300; from the default linear guess (iron at its initial mu_r 1e4, |B| up to 4e4 T) |R|
        # overflows that at the first iteration and the solve stops with law_not_finite (measured; the legacy table, mu_r
        # 1e3, starts at 1.6e308 and converges by the update test). Any start reaches the same converged state.
        doc["solver"] = {"static": {"initial_guess": "transparent"}}
        return doc

    res = solve(transparent(C.sleeve(mat, I0=I0, three_d=True)))
    vac = solve(C.sleeve(C.VACUUM, I0=I0, three_d=True))
    sec = solve(transparent(C.sleeve(C.object_law("secant"), I0=I0, three_d=True)))
    converged(res)
    fd = fd_ring(solve, lambda cur: transparent(C.sleeve(mat, I0=I0, three_d=True, wire_current=cur)), 1e-3 * I0,
                 body="wire", I_static=I0)
    pk = C.pickup(res)
    L0 = C.pickup(vac)["L_p_from_flux_H"]
    dL, dL_sec = pk["L_p_from_flux_H"] - L0, C.pickup(sec)["L_p_from_flux_H"] - L0
    print(f"L_p {pk['L_p_from_flux_H']:.10e} FD {fd['L_H']:.10e}; dL {dL:.4e} secant {dL_sec:.4e}; Gamma "
          f"{C.gamma(res, 'wire'):.6e} vac {C.gamma(vac, 'wire'):.6e}")
    assert pk["L_p_from_flux_H"] == pytest.approx(fd["L_H"], rel=TOL_FD_3D)
    assert abs(dL) < 0.05 * dL_sec
    assert C.gamma(res, "wire") == pytest.approx(C.gamma(vac, "wire"), rel=TOL_SLEEVE_GAMMA_FAR_3D)


# ------------------------------------------------------------------------------------------- sphere, 2D against 3D
def _dL(solve, material, B0, three_d=True):
    res = solve(C.sphere(material, B0, three_d=three_d))
    vac = solve(C.sphere(C.VACUUM, B0, three_d=three_d))
    return res, C.pickup(res)["L_p_from_flux_H"] - C.pickup(vac)["L_p_from_flux_H"]


@SLOW
def test_legacy_sphere_keeps_the_secant_3d(solve):
    """Runs on the base tree. Legacy knee, B0 = 1 T (B_in 2.332 T, mu_s,r 6.98, mu_d,r 1): the sphere adds what a
    linear sphere of mu_s,r adds on the same mesh, and no new output; the same design in the axisymmetric engine
    agrees within the 3D discretization (it measures TOL_2D3D)."""
    st = C.sphere_interior(C.KNEE, 1.0)
    res, dL = _dL(solve, C.KNEE, 1.0)
    _, dL_lin = _dL(solve, C.linear(st["mu_r_transverse"]), 0.0)
    _, dL_2d = _dL(solve, C.KNEE, 1.0, three_d=False)
    print(f"3D knee: dL {dL:.6e} linear mu_s {dL_lin:.6e} rel {C.rel(dL, dL_lin):.3e}; 2D {dL_2d:.6e} rel "
          f"{C.rel(dL, dL_2d):.3e}")
    assert dL == pytest.approx(dL_lin, rel=TOL_SPHERE_3D)
    assert dL == pytest.approx(dL_2d, rel=TOL_2D3D)
    assert "small_signal" not in C.pickup(res) and UNMODELLED not in C.finding_codes(res)
    assert "inductance" not in res.data["static"]


def _dL2(solve, material, B0, three_d=True):
    """_dL with the resolved 3D sphere (SPHERE_ORDER_3D, SPHERE_H_3D); the axisymmetric engine's design as before."""
    kw = {"order": SPHERE_ORDER_3D, "h": SPHERE_H_3D} if three_d else {}
    res = solve(C.sphere(material, B0, three_d=three_d, **kw))
    vac = solve(C.sphere(C.VACUUM, B0, three_d=three_d, **kw))
    return res, C.pickup(res)["L_p_from_flux_H"] - C.pickup(vac)["L_p_from_flux_H"]


def _centre_bias(res, three_d=True) -> float:
    if three_d:
        S = res.sample([0.0], [0.0], [0.0])
        return float(np.sqrt(S["Bx"][0] ** 2 + S["By"][0] ** 2 + S["Bz"][0] ** 2))
    S = res.sample([0.0], [0.0])
    return float(np.hypot(S["Br"][0], S["Bz"][0]))


@SLOW
@pytest.mark.parametrize("B0", [0.67, 1.5])
def test_sphere_parallel_signal_3d(solve, B0):
    """The object law, on the resolved sphere (order 2): the sphere adds what a linear sphere of mu_d,r adds (the
    default model) and of mu_s,r ("secant"), at the discrete interior bias; the 3D and the axisymmetric engines agree
    on the bias and on dL; far beyond the data (B0 1.5 T, mu_d,r = 1) it adds almost nothing (|dL| below 10 % of the
    secant's)."""
    law = C.law_of(C.object_law())
    cf = C.sphere_interior(C.object_law(), B0)
    res, dL = _dL2(solve, C.object_law(), B0)
    res2, dL_2d = _dL2(solve, C.object_law(), B0, three_d=False)
    B_in, B_2d = _centre_bias(res), _centre_bias(res2, three_d=False)
    mu = ref.incremental_mu_r(law, B_in)
    _, dL_sec = _dL2(solve, C.object_law("secant"), B0)
    _, ref_s = _dL2(solve, C.linear(mu["transverse"]), 0.0)
    print(f"B0 {B0}: B_in {B_in:.6f} (2D {B_2d:.6f}, closed form {cf['B_in_T']:.6f}) mu_d {mu['parallel']:.4g} mu_s "
          f"{mu['transverse']:.4g}; dL {dL:.6e} 2D {dL_2d:.6e} rel {C.rel(dL, dL_2d):.3e}; secant {dL_sec:.6e} "
          f"linear mu_s {ref_s:.6e} rel {C.rel(dL_sec, ref_s):.3e}")
    assert B_in == pytest.approx(cf["B_in_T"], rel=TOL_SPHERE_BIAS_3D)  # premise: the closed form, to the ring's effect
    assert dL_sec == pytest.approx(ref_s, rel=TOL_SPHERE_3D)
    if abs(mu["parallel"] - 1.0) < 1e-9:
        assert abs(dL) < 0.1 * abs(dL_sec)
    else:
        _, ref_d = _dL2(solve, C.linear(mu["parallel"]), 0.0)
        print(f"linear mu_d {ref_d:.6e} rel {C.rel(dL, ref_d):.3e}; secant against it {C.rel(dL_sec, ref_d):.3e}")
        assert dL == pytest.approx(ref_d, rel=TOL_SPHERE_3D_SAMPLED)
        assert dL == pytest.approx(dL_2d, rel=TOL_SPHERE_2D3D)


@SLOW
@pytest.mark.parametrize("curve,B0,fires,bound", [("unknown", 0.67, True, False), ("normal", 0.67, True, True),
                                                 ("normal", 0.004, False, False)])
def test_unmodelled_finding_3d(solve, curve, B0, fires, bound):
    """law.small_signal_unmodelled in 3D: for an object law whose curve is unknown (the default) or anhysteretic at
    any bias; for a normal curve under a static bias above 1 % of the saturation polarization (0.02 T here), with the
    result marked as an upper bound (B0 0.67 T); not for a normal curve at a small bias (B0 0.004 T)."""
    res = solve(C.sphere(C.object_law(curve=curve), B0, three_d=True))
    f = [x for x in res.data.get("findings", []) if x.get("code") == UNMODELLED]
    bias = C.pickup(res)["small_signal"]["fe"]["max_bias_T"]
    print(f"{curve} B0 {B0}: max_bias_T {bias:.6f}; findings {len(f)}")
    assert (len(f) == 1) == fires, res.data.get("findings")
    if fires:
        assert f[0]["details"].get("upper_bound", False) == bound and f[0]["details"]["max_bias_T"] == bias, f[0]


# ------------------------------------------------------------------------------------------- inductance
@SLOW
def test_incremental_inductance_is_the_derivative_of_the_energy_3d(solve):
    """Two windings around an iron cylinder, the second without current: dW/d(NI_j) = NI_1 L_1j per turn
    squared (one current-carrying winding: dW = I dLambda), so the first row of static.inductance's incremental
    matrix is the derivative of static.energy_J (finite differences of static solves, same mesh); the matrix is
    symmetric; the apparent inductance of the first winding is its linkage over its current; the axisymmetric engine
    gives the same matrix within the 3D discretization."""
    NI1 = 3000.0
    make = lambda a, b: C.solenoid(C.object_law(), a, b, three_d=True)  # noqa: E731
    res = solve(make(NI1, 0.0))
    converged(res)
    ind = res.data["static"]["inductance"]
    assert ind["windings"] == ["w1", "w2"]
    L = np.asarray(ind["incremental_H_per_turn2"], float)
    assert abs(L[0, 1] - L[1, 0]) <= 1e-8 * abs(L[0, 1])
    d = 1e-3 * NI1
    for j, (a, b) in enumerate([(1.0, 0.0), (0.0, 1.0)]):
        W = {s: solve(make(NI1 + s * a * d, s * b * d)).data["static"]["energy_J"] for s in (-1.0, 1.0)}
        dW = (W[1.0] - W[-1.0]) / (2 * d)
        print(f"L[0][{j}] {L[0, j]:.10e} FD {dW / NI1:.10e}")
        assert L[0, j] == pytest.approx(dW / NI1, rel=TOL_FD_3D)
    L2 = np.asarray(solve(C.solenoid(C.object_law(), NI1, 0.0)).data["static"]["inductance"]["incremental_H_per_turn2"])
    assert C.np_rel(L, L2) < TOL_2D3D
    res_bg = solve(C.solenoid(C.object_law(), NI1, 0.0, B0=0.5, three_d=True))
    assert res_bg.data["static"]["inductance"]["apparent_H_per_turn2"] is None


@SLOW
def test_saturated_inductance_of_a_circuit_driven_winding_3d(solve):
    """w1 driven through a current circuit (100 turns at 200 A: 2e4 ampere-turns, the core at about 2 T) and w2 without
    current: incremental_H_per_turn2[0][j] is d(energy)/d(NI_j) / NI_1 (finite differences in the circuit's current
    and in w2's ampere-turns), the matrix is symmetric, the incremental self-inductance is below 0.8 of the apparent
    one (the core is saturated), the apparent inductance carries the circuit's ampere-turns (turns x current), and
    the axisymmetric engine gives the same incremental and apparent inductances within the 3D discretization."""
    turns, I1 = 100.0, 200.0
    NI1 = turns * I1
    make = lambda i1, b: C.solenoid(C.object_law(), 0.0, b, three_d=True, w1_circuit=(turns, i1))  # noqa: E731
    res = solve(make(I1, 0.0))
    converged(res)
    ind = res.data["static"]["inductance"]
    L = np.asarray(ind["incremental_H_per_turn2"], float)
    app = ind["apparent_H_per_turn2"]
    assert ind["windings"] == ["w1", "w2"] and app[0] is not None and app[1] is None, ind
    assert abs(L[0, 1] - L[1, 0]) <= 1e-8 * abs(L[0, 1])
    dI = 1e-3 * I1
    W = {s: solve(make(I1 + s * dI, 0.0)).data["static"]["energy_J"] for s in (-1.0, 1.0)}
    FD0 = (W[1.0] - W[-1.0]) / (2 * turns * dI) / NI1
    d2 = 1e-3 * NI1
    W2 = {s: solve(make(I1, s * d2)).data["static"]["energy_J"] for s in (-1.0, 1.0)}
    FD1 = (W2[1.0] - W2[-1.0]) / (2 * d2) / NI1
    two = solve(C.solenoid(C.object_law(), 0.0, 0.0, w1_circuit=(turns, I1)))
    ind2 = two.data["static"]["inductance"]
    print(f"saturated: L {L.tolist()} FD [{FD0:.10e}, {FD1:.10e}]; apparent {app[0]:.6e}; ratio {L[0, 0] / app[0]:.3f}; "
          f"2D L {ind2['incremental_H_per_turn2']} apparent {ind2['apparent_H_per_turn2']}")
    assert L[0, 0] == pytest.approx(FD0, rel=TOL_FD_3D)
    assert L[0, 1] == pytest.approx(FD1, rel=TOL_FD_3D)
    assert L[0, 0] < 0.8 * app[0]
    assert C.np_rel(L, np.asarray(ind2["incremental_H_per_turn2"], float)) < TOL_2D3D
    assert app[0] == pytest.approx(ind2["apparent_H_per_turn2"][0], rel=TOL_2D3D)


@SLOW
def test_inductance_of_a_poloidal_winding_3d(solve):
    """A poloidal (toroidal-field) winding around a toroidal core (the harmonic current of the 3D poloidal winding):
    incremental_H_per_turn2 is d(energy)/d(NI) / NI (finite differences), and the axisymmetric engine gives the same
    incremental and apparent inductances within the 3D discretization (its own are checked against the closed form in
    the axisymmetric tests)."""
    NI = C.ring_core_NI(300.0)
    make = lambda a: C.toroid(C.object_law(), a, three_d=True)  # noqa: E731
    res = solve(make(NI))
    converged(res)
    ind = res.data["static"]["inductance"]
    L = ind["incremental_H_per_turn2"][0][0]
    d = 1e-3 * NI
    W = {s: solve(make(NI + s * d)).data["static"]["energy_J"] for s in (-1.0, 1.0)}
    FD = (W[1.0] - W[-1.0]) / (2 * d) / NI
    two = solve(C.toroid(C.object_law(), NI)).data["static"]["inductance"]
    print(f"poloidal winding: L {L:.10e} FD {FD:.10e} rel {C.rel(L, FD):.2e}; apparent {ind['apparent_H_per_turn2']}; "
          f"2D L {two['incremental_H_per_turn2']} apparent {two['apparent_H_per_turn2']}")
    assert ind["windings"] == ["bias"]
    assert L == pytest.approx(FD, rel=TOL_FD_3D)
    assert L == pytest.approx(two["incremental_H_per_turn2"][0][0], rel=TOL_2D3D)
    assert ind["apparent_H_per_turn2"][0] == pytest.approx(two["apparent_H_per_turn2"][0], rel=TOL_2D3D)
