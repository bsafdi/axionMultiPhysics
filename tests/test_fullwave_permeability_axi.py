"""The full-wave (RF) permeability of magnetic material at a static bias, axisymmetric engine (docs/design_format.md,
"Full-wave analysis beyond MQS"; the object `bh` law's `small_signal` data).

Contract under test (docs/design_format.md, "Full wave" under "Tabulated B-H law"):

* A full-wave sweep through a region of an object law uses its reversible data: at each point the relative
  permeability tensor mu_t(f, |B|) (I - b b^T) + mu_p(f, |B|) b b^T of the static total field B = |B| b, complex
  (Im >= 0: magnetic loss), at the sweep frequency f. In the axisymmetric engine the static field of a region is
  poloidal or toroidal, and the readout family is TE (poloidal RF H) or TM (toroidal RF H): a TM readout over a
  toroidal bias sees mu_p, over a poloidal bias mu_t; a TE readout over a toroidal bias sees mu_t; a TE readout over a
  poloidal bias sees the 2x2 tensor in the r-z plane.
* The magnetic dissipation (omega/2) int H^* Im(mu) H is part of the material's `bulk_losses` and of `R_bulk_ohm`, so
  that the power balance holds; surface losses use H of the same operator.
* `fullwave.small_signal` reports the model per object-law material; legacy string laws keep their present behaviour
  (the secant at the static field) with no new output.

References, all independent of the engine code: closed forms (tests/reference/fullwave_permeability_reference.py: the
ring core along its toroidal bias, the lossy filled coaxial line and its resonance, the permeable conducting sphere,
the straight-wire sleeve); linear designs on the same mesh where the bias selects one value exactly; the engine's
quasi-static pickup problem with the same reversible data in the low-frequency limit. Tolerances are next to each
constant, from measurements of the linear and legacy analogues on the tree before this feature (the base tree).

The tests named `*linear_path*` and `*legacy*` ran on the base tree and must pass there.
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

import axionmultiphysics as axmp

import _fullwave_permeability_cases as C

ref = C.ref
UNMODELLED = "law.small_signal_unmodelled"

# Object-law design against the linear design of the selected value, same mesh: one operator assembled two ways
# (element constant against point values), a direct solve; the pickup problem's analogue measured 1e-10. Round-off.
TOL_SAME_OPERATOR = 1e-9
# The two values of a pure-orientation case must move Z by more than this (premise, measured on the base tree with the
# linear designs), so that swapping them or dropping the anisotropy fails TOL_SAME_OPERATOR by far.
PREMISE_SEPARATION = 0.05
# Ring core along a toroidal bias, full wave against the quasi-static closed form of dZ: the difference is the full
# wave's own correction, of order (k l)^2 inside the core (k = k0 sqrt|mu_r|, l ~ 0.1 m), so it grows as f^2 |mu_r|;
# measured on the base tree: linear core mu_r 40: 1.4e-7, 1.6e-6, 1.4e-5 at 3e4, 1e5, 3e5 Hz; legacy knee (secant
# 1000 at 400 A/m) 2.6e-6, 2.9e-5, 2.6e-4 (so its test stops at 1e5 Hz). The data below have |mu_r| <= 60 at 3e4 Hz and
# <= 23 at 3e5 Hz (at most 1e-5 expected); 10x the linear core's largest: 2e-4.
TOL_RING_CORE = 2e-4
# The copper block on the core (iron on its field side): Gamma = the vacuum core's (H = G/r of the toroidal readout,
# whatever mu) up to the same full-wave correction: measured 2.2e-7, 2.4e-6, 2.2e-5 (linear core mu_r 40); 10x.
TOL_RING_GAMMA = 2e-4
# Power balance with magnetic loss: the solver's own identity (measured 1e-12 .. 1e-9 for dielectric loss,
# tests/test_fullwave.py asserts 1e-8).
TOL_POWER_BALANCE = 1e-8
# Filled coax against the lossy transmission line: tests/test_fullwave.py asserts 5e-3 for a dielectric fill; measured
# on the base tree for a magnetic linear fill (mu_r 4.3) with dielectric loss (Q 20) across the resonance: Z 7.6e-4 to
# 2.9e-3 (largest at the peak), Gamma 3.4e-4 to 3.4e-3. 2e-2 (7x, 6x): the plants move Z at the peak by more than
# 35 % (the lowest row's data: mu'' 35 % lower) up to a factor 20 (the real part only).
TOL_COAX = 2e-2
TOL_COAX_GAMMA = 2e-2
# A closed line: R_bulk_ohm (a field integral) against Re Z (the port); measured with the dielectric fill.
TOL_BULK = 1e-6
# Sphere at the centre of the loop against the polarizability closed form: tests/test_fullwave.py asserts 3e-3 for the
# conducting sphere (measured 6e-4 .. 9e-4); the loop's l = 3 part enters at (a/R)^4 = 1e-4; measured on the base tree
# for the linear permeable conducting sphere (mu_r 5): 1.9e-3, 1.05e-3, 1.35e-3 at 1e2, 1e3, 1e4 Hz, and the linear
# sphere in the background (mu_r 3.6): 1.4e-3. 1e-2 (5x); the smallest plant effect at a tested row is 3.7e-2 (the
# real part only, at 1e4 Hz).
TOL_SPHERE = 1e-2
# Sleeve: straight-wire closed form (model error of order rho_i/R: 3.3e-4 .. 2.6e-3 measured for the pickup) and
# Gamma = the vacuum sleeve's (pickup: 1e-2 .. 1.1e-2); measured in the full wave with the linear sleeve (mu_r 30) on the
# base tree: dZ 1.6e-3, Gamma 1.06e-2 at every frequency. 3e-2 (19x) and 0.1 (9x); the Gamma plants move it by 100 %.
TOL_SLEEVE = 3e-2
TOL_SLEEVE_GAMMA = 0.1
# Legacy knee sphere against the linear sphere of its secant, same mesh: the discretized interior bias is not exactly
# uniform (1.76e-3 measured for the pickup problem); measured in the full wave on the base tree: 4.5e-3. 2e-2
# (4.4x; the plant, the unbiased mu_r, moves dZ by 50 %).
TOL_LEGACY_SPHERE = 2e-2
# Low-frequency full wave against the engine's quasi-static pickup problem: tests/test_fullwave.py's template test
# asserts 1e-5 (L) and 2e-5 (Gamma) at k R = 1e-3; measured on the base tree with linear material (mu_r 10): L 4.1e-7,
# 2.4e-7 and Gamma 1.3e-6, 1.9e-9 (core, sphere); the ring core 1.1e-5 and 2.6e-5 at k R = 2.2e-3, so it runs at
# 2e5 Hz (k R 8.8e-4, (k R)^2 scaling: 1.8e-6, 4.2e-6). The data have mu_t 30 (3x the linear analogue's interior
# correction); 1e-5 and 5e-5.
TOL_MQS_L = 1e-5
TOL_MQS_GAMMA = 5e-5

_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("fw_permeability_axi")

    def run(doc: dict):
        key = json.dumps(doc, sort_keys=True)
        if key not in _SOLVED:
            _SOLVED[key] = axmp.Design(copy.deepcopy(doc)).solve(root / f"s{len(_SOLVED)}", verbose=0)
        return _SOLVED[key]

    return run


def reports_reversible(res):
    """The new report of an object-law design: the model, no unmodelled warning (reversible data are given)."""
    ss = res.data["fullwave"]["small_signal"]
    assert ss["fe"]["model"] == "reversible", ss
    assert UNMODELLED not in C.finding_codes(res), res.data.get("findings")


def reports_nothing_new(res):
    """A legacy-law design: no small-signal report, no law finding (each consumer's present behaviour)."""
    assert "small_signal" not in res.data["fullwave"], res.data["fullwave"].keys()
    assert not [c for c in C.finding_codes(res) if (c or "").startswith("law.")], res.data.get("findings")
    assert not C.law_codes_in_warnings(res), res.data["warnings"]


def loop_h0(vac) -> float:
    """The loop's field per ampere at the sphere's centre, sampled 1 mm off the axis (relative change (r/R)^2 = 4e-6;
    a point on the axis can lie on an element edge)."""
    h0 = float(vac.sample([1e-3], [0.0])["pickup_Bz"][0]) / MU0
    assert math.isfinite(h0) and h0 > 0, h0
    return h0


def gamma_rel(a, b) -> float:
    ga, gb = a["surface_Gamma"], b["surface_Gamma"]
    assert set(ga) == set(gb), (ga, gb)
    return max(C.rel(ga[k], gb[k]) for k in gb)


# ------------------------------------------------------------------- pure orientations: one value, exactly
X_PAR, Y_TR = 40.0, 900.0     # real, constant data: the object law must equal the linear design of the selected one

ORIENT = {
    # TM readout over a toroidal bias: parallel everywhere
    "port_toroidal_bias": (lambda m: C.ring_core(m, C.ring_core_NI(300.0)), "parallel"),
    # TM readout over a poloidal bias (background, no winding): transverse everywhere
    "port_poloidal_bias": (lambda m: C.ring_core(m, 0.0, B0=0.2), "transverse"),
    # TE readout over a toroidal bias: transverse everywhere
    "azimuthal_toroidal_bias": (lambda m: C.sleeve(m, C.sleeve_NI(300.0)), "transverse"),
}


@pytest.mark.parametrize("case", ORIENT)
def test_pure_orientation_selects_one_value(solve, case):
    """Where the static and readout fields are parallel (or perpendicular) at every point, the design
    with reversible data (mu_p, mu_t) is the linear design of mu_p (or mu_t), on the same mesh: Z at every frequency
    and the surface Gamma of every conductor (the ring core's copper block, the sleeve's wire with the sleeve on its
    field side). Plants: the values swapped, the anisotropy dropped, the unbiased initial permeability (1e4)."""
    make, which = ORIENT[case]
    r = solve(make(C.obj(X_PAR, Y_TR)))
    lin = solve(make(C.linear(X_PAR if which == "parallel" else Y_TR)))
    reports_reversible(r)
    assert C.max_rel(C.Zs(r), C.Zs(lin)) < TOL_SAME_OPERATOR, (C.Zs(r), C.Zs(lin))
    for a, b in zip(C.rows(r), C.rows(lin)):
        assert gamma_rel(a, b) < TOL_SAME_OPERATOR, (a["surface_Gamma"], b["surface_Gamma"])


@pytest.mark.parametrize("case", ORIENT)
def test_pure_orientation_premise_on_the_linear_path(solve, case):
    """Runs on the base tree. The two values move Z apart by more than PREMISE_SEPARATION (so the test above fails
    under a swap or an isotropic tensor), and Gamma where it should not depend on mu (TM: H is the readout current's)."""
    make, which = ORIENT[case]
    a, b = solve(make(C.linear(X_PAR))), solve(make(C.linear(Y_TR)))
    sep = C.max_rel(C.Zs(a), C.Zs(b))
    print(f"\n{case}: |Z(mu {X_PAR}) - Z(mu {Y_TR})| / |Z| = {sep:.3e}")
    assert sep > PREMISE_SEPARATION, sep


# --------------------------------------------------------------- ring core: loss along a toroidal bias
def _mu_par_constant(f, B=0.0):
    return complex(ref.debye(f, 60.0 + 0.0j, 20.0, 1.0e5))      # 58.6+7.7i at 3e4 .. 21.9+5.9i at 3e5


def _mu_par_linear_in_B(f, B):
    return 1.0 + (_mu_par_constant(f) - 1.0) * (1.0 - 0.25 * B)  # passive for B <= 4 T


RING_DATA = {"constant_in_B": _mu_par_constant, "linear_in_B": _mu_par_linear_in_B}
RING_H_MID = 300.0      # bias at r = 0.1: the core's B runs from about 1.2 to 1.4 T (B-dependent data differ by 30 %)


@pytest.mark.parametrize("data", RING_DATA)
def test_ring_core_loss_along_the_bias(solve, data):
    """Ring core in a toroidal bias, TM readout (parallel), frequency-dependent complex mu_p (a Debye
    relaxation; mu_t = 900 must not enter): dZ = Z - Z(vacuum core) = -i omega mu0 (h/2 pi) int (mu_p(f, B(r)) - 1)
    dr/r with B(r) = B(H = NI/(2 pi r)) of the law (exact for a toroidal winding). The magnetic loss is the
    material's bulk loss (power balance), and the block's Gamma is the vacuum core's (H = G/r).
    Plants: the unbiased mu_r; the real part only (Re dZ = 0); one frequency's data at all frequencies; the B = 0
    column (linear_in_B: 30 % off); the transverse value."""
    fn = RING_DATA[data]
    NI = C.ring_core_NI(RING_H_MID)
    r = solve(C.ring_core(C.obj(fn, Y_TR), NI))
    vac = solve(C.ring_core(C.VACUUM, NI))
    reports_reversible(r)
    (r1, r2), h = C.RING_CORE["r"], C.RING_CORE["z"][1] - C.RING_CORE["z"][0]
    for row, rv in zip(C.rows(r), C.rows(vac)):
        f = row["f_Hz"]
        exact = ref.ring_core_dZ(f, h, r1, r2, lambda rr: fn(f, C.fk_B_of_H(NI / (2 * math.pi * rr))))
        dZ = C.Z(row) - C.Z(rv)
        assert C.rel(dZ, exact) < TOL_RING_CORE, (f, dZ, exact)
        assert row["power_balance_rel"] < TOL_POWER_BALANCE, row
        assert C.rel(row["bulk_losses"]["fe"]["R_ohm"], exact.real) < TOL_RING_CORE, (row["bulk_losses"], exact)
        assert C.rel(row["surface_Gamma"]["block"], rv["surface_Gamma"]["block"]) < TOL_RING_GAMMA


def test_ring_core_reference_on_the_linear_path(solve):
    """Runs on the base tree: a linear core (mu_r 40) against the same closed form, the block's Gamma against the
    vacuum core's. Sets TOL_RING_CORE and TOL_RING_GAMMA."""
    NI = C.ring_core_NI(RING_H_MID)
    lin, vac = solve(C.ring_core(C.linear(X_PAR), NI)), solve(C.ring_core(C.VACUUM, NI))
    (r1, r2), h = C.RING_CORE["r"], C.RING_CORE["z"][1] - C.RING_CORE["z"][0]
    for row, rv in zip(C.rows(lin), C.rows(vac)):
        f = row["f_Hz"]
        exact = ref.ring_core_dZ(f, h, r1, r2, lambda rr: X_PAR)
        e, g = C.rel(C.Z(row) - C.Z(rv), exact), C.rel(row["surface_Gamma"]["block"], rv["surface_Gamma"]["block"])
        print(f"\nring core linear f {f:.0e}: dZ {e:.2e}, Gamma(block) {g:.2e}")
        assert e < TOL_RING_CORE and g < TOL_RING_GAMMA


def _knee_mu_s(H, mu_r=1000.0, B_sat=2.0):
    Hs = B_sat / (MU0 * mu_r)
    B = MU0 * mu_r * H if H <= Hs else B_sat + MU0 * (H - Hs)
    return B / (MU0 * H)


MU0 = ref.MU0


RING_FREQS_LEGACY = [3.0e4, 1.0e5]   # the secant at 400 A/m is 1000: (k l)^2 reaches 2.6e-4 at 3e5 Hz (measured)


@pytest.mark.parametrize("H_mid", [400.0, 2.0e4])
def test_legacy_port_over_a_toroidal_bias_keeps_the_secant(solve, H_mid):
    """Runs on the base tree. A legacy knee core along a toroidal bias: the full wave keeps the secant B/H at the
    static field, dZ = closed form with mu_s(r) (exact: H = NI/(2 pi r)), and reports nothing new. The TM impedance is
    -i omega (L_p + correction), with L_p the quasi-static pickup's and the full-wave operator only in the O((k l)^2)
    correction, so at these frequencies this test pins the pickup's secant; the full-wave operator of legacy laws is
    pinned bitwise by the harness entry fullwave2d_iron_tm_axi (the plant "unbiased mu_r in the 2D full wave" passes
    here and fails there)."""
    NI = C.ring_core_NI(H_mid)
    fq = RING_FREQS_LEGACY
    r, vac = solve(C.ring_core(C.KNEE, NI, freqs=fq)), solve(C.ring_core(C.VACUUM, NI, freqs=fq))
    reports_nothing_new(r)
    (r1, r2), h = C.RING_CORE["r"], C.RING_CORE["z"][1] - C.RING_CORE["z"][0]
    for row, rv in zip(C.rows(r), C.rows(vac)):
        f = row["f_Hz"]
        exact = ref.ring_core_dZ(f, h, r1, r2, lambda rr: _knee_mu_s(NI / (2 * math.pi * rr)))
        e = C.rel(C.Z(row) - C.Z(rv), exact)
        print(f"\nlegacy knee ring core H_mid {H_mid:.0e} f {f:.0e}: dZ against the secant closed form {e:.2e}")
        assert e < TOL_RING_CORE, (f, e)


# ------------------------------------------------------------------- filled coax: resonance and Q
# Transverse data: a Debye relaxation that puts the sealed line's half-wave TEM resonance near 80 MHz with a magnetic
# Q of about 20 (mu_t = 4.35 + 0.2i at 80 MHz); the parallel value is far off and must not enter.
COAX_MU_T = (4.4, 3.6, 3.0e8)          # mu_s, mu_inf, f_r
COAX_F_ROWS = [5.0e7, 7.0e7, 7.6e7, 7.9e7, 8.2e7, 8.5e7, 8.8e7, 9.4e7, 1.1e8]
COAX_FREQS = COAX_F_ROWS[1:-1]


def _coax_mu_t(f, B=0.0):
    return complex(ref.debye(f, *COAX_MU_T))


def _coax_reference(f, mu_r, eps_r=1.0):
    g = C.COAX
    return ref.two_stub_port(f, g["a"], g["b"], g["g"], g["l1"], g["l2"], mu_r, eps_r)


def test_filled_coax_resonance_follows_the_transverse_permeability(solve):
    """The sealed coax with both stubs filled, poloidal bias (background), TM readout: transverse
    everywhere, so the line is the lossy transmission line of mu_t(f): Z (and with it the resonance near 80 MHz and its
    Q of about 20) and the walls' Gamma against the closed form at every frequency, R_bulk = Re Z (sealed: no
    radiation), power balance. Plants: the real part only (an unloaded resonance, Z 20x off at the peak), the parallel
    value (50: resonance at 23 MHz), the unbiased mu_r (1e4), one frequency's data."""
    r = solve(C.filled_coax(C.obj(50.0, _coax_mu_t, f_rows=COAX_F_ROWS), COAX_FREQS))
    reports_reversible(r)
    for row in C.rows(r):
        f = row["f_Hz"]
        ex = _coax_reference(f, _coax_mu_t(f))
        assert C.rel(C.Z(row), ex["Z"]) < TOL_COAX, (f, C.Z(row), ex["Z"])
        assert C.rel(row["surface_Gamma"]["coax"], ex["Gamma"]) < TOL_COAX_GAMMA, (f, row["surface_Gamma"], ex)
        assert C.rel(row["R_bulk_ohm"], row["Z_re_ohm"]) < TOL_BULK, row
        assert row["power_balance_rel"] < TOL_POWER_BALANCE, row   # with the flux constraint's work (constraint_power_W)
    # the resonance: |Z| peaks at the closed form's peak frequency among the rows
    zs = [abs(C.Z(x)) for x in C.rows(r)]
    zx = [abs(_coax_reference(x["f_Hz"], _coax_mu_t(x["f_Hz"]))["Z"]) for x in C.rows(r)]
    assert int(np.argmax(zs)) == int(np.argmax(zx))


def test_filled_coax_reference_on_the_linear_path(solve):
    """Runs on the base tree: the same line filled with a linear material (mu_r 4.3, eps_r 1 with tan_delta 0.05,
    a damped resonance of the same frequency and width) against the same closed form with complex eps. Sets TOL_COAX
    and TOL_COAX_GAMMA."""
    tand = 0.05
    r = solve(C.filled_coax(C.linear(4.3, tan_delta=tand), COAX_FREQS))
    for row in C.rows(r):
        f = row["f_Hz"]
        ex = _coax_reference(f, 4.3, 1.0 + 1j * tand)
        e, g = C.rel(C.Z(row), ex["Z"]), C.rel(row["surface_Gamma"]["coax"], ex["Gamma"])
        b = C.rel(row["R_bulk_ohm"], row["Z_re_ohm"])
        print(f"\nfilled coax linear f {f:.3e}: |Z| {abs(C.Z(row)):.3e}, Z {e:.2e}, Gamma {g:.2e}, R_bulk/Re Z {b:.2e}, "
              f"power balance {row['power_balance_rel']:.2e}")
        assert b < TOL_BULK and row["power_balance_rel"] < TOL_POWER_BALANCE
        assert e < TOL_COAX and g < TOL_COAX_GAMMA, (f, e, g)


# ------------------------------------------------------------------- the skin problem: a permeable conductor
SKIN_SIGMA = 1.0e6
SKIN_FREQS = [1.0e2, 1.0e3, 1.0e4]


def _skin_mu(f, B=0.0):
    return complex(ref.debye(f, 6.0, 3.0, 2.0e3))    # 6.0+0.3i at 100 Hz .. 3.1+0.6i at 1e4 Hz


@pytest.mark.parametrize("bias", ["coil", "background"])
def test_permeable_conducting_sphere_against_the_skin_closed_form(solve, bias):
    """A conducting sphere (sigma 1e6 S/m) with isotropic reversible data (mu_p = mu_t, complex,
    frequency-dependent) at the centre of the loop: dZ = -i omega mu0 alpha h0^2 with the exact polarizability of a
    permeable conducting sphere (eddy currents and magnetic loss together; h0 the loop's field per ampere at the
    centre, from the vacuum design). Biased by a small coil or by a 0.67 T background: isotropic data must not depend
    on the bias. Power balance with both losses. Plants: the real part only; mu = 1 in the skin depth (the
    unbiased mu_r: mu_r 1e4); one frequency's data."""
    kw = {"coil": {}, "background": {"B0": 0.67, "coil": False}}[bias]
    mat = C.obj(_skin_mu, _skin_mu, sigma_S_m=SKIN_SIGMA)
    r, vac = solve(C.sphere_loop(mat, SKIN_FREQS, **kw)), solve(C.sphere_loop(None, SKIN_FREQS, **kw))
    reports_reversible(r)
    h0 = loop_h0(vac)
    for row, rv in zip(C.rows(r), C.rows(vac)):
        f = row["f_Hz"]
        exact = ref.loop_impedance_change(f, ref.sphere_polarizability(C.SPHERE["a"], _skin_mu(f), SKIN_SIGMA, f), h0)
        dZ = C.Z(row) - C.Z(rv)
        assert C.rel(dZ, exact) < TOL_SPHERE, (f, dZ, exact)
        assert row["power_balance_rel"] < 1e-6, row       # tests/test_fullwave.py's bound with eddy currents


def test_permeable_conducting_sphere_on_the_linear_path(solve):
    """Runs on the base tree: a linear permeable conducting sphere (mu_r 5, sigma 1e6) against the same closed form.
    Sets TOL_SPHERE."""
    mat = C.linear(5.0, sigma_S_m=SKIN_SIGMA)
    r, vac = solve(C.sphere_loop(mat, SKIN_FREQS)), solve(C.sphere_loop(None, SKIN_FREQS))
    h0 = loop_h0(vac)
    for row, rv in zip(C.rows(r), C.rows(vac)):
        f = row["f_Hz"]
        exact = ref.loop_impedance_change(f, ref.sphere_polarizability(C.SPHERE["a"], 5.0, SKIN_SIGMA, f), h0)
        e = C.rel(C.Z(row) - C.Z(rv), exact)
        print(f"\nconducting sphere linear mu 5, f {f:.0e}: {e:.2e}; power balance {row['power_balance_rel']:.1e}; "
              f"h/delta {r.data['fullwave'].get('mesh_h_over_skin_depth_max')}")
        assert e < TOL_SPHERE and row["power_balance_rel"] < 1e-6, (f, e)


# ------------------------------------------------------------- a sphere along its bias, field-dependent data
SPHERE_B0 = 0.67          # the FK sphere's interior bias is then about 1.98 T (closed form, N = 1/3)
SPHERE_FREQS = [1.0e3, 1.0e4]


def _sphere_mu_p(f, B):
    return (6.0 + 2.0j) * (1.0 - 0.2 * B) * (1.0 if f < 3e3 else 0.8)    # 3.6+1.2i at the bias, 1e3 Hz


@pytest.mark.parametrize("contrast", ["mild", "strong"])
def test_sphere_answers_along_its_bias(solve, contrast):
    """A non-conducting sphere in a uniform background (bias uniform inside and along z), TE readout by
    the loop: its l = 1 response sees only mu_p at the interior bias B_in (closed form), alpha = 4 pi a^3
    (mu_p - 1)/(mu_p + 2); the transverse value (3x or 300x mu_p) enters the loop's l = 3 part only, (a/R)^4 = 1e-4.
    Plants: the transverse value or an isotropic tensor; the B = 0 column (mu_p 6+2i: 16 % off); the unbiased mu_r."""
    mu_t = {"mild": 10.0 + 1.0j, "strong": 1000.0}[contrast]
    r = solve(C.sphere_loop(C.obj(_sphere_mu_p, mu_t), SPHERE_FREQS, B0=SPHERE_B0, coil=False))
    vac = solve(C.sphere_loop(None, SPHERE_FREQS, B0=SPHERE_B0, coil=False))
    reports_reversible(r)
    B_in = C.sphere_interior_B(SPHERE_B0)
    h0 = loop_h0(vac)
    for row, rv in zip(C.rows(r), C.rows(vac)):
        f = row["f_Hz"]
        exact = ref.loop_impedance_change(f, ref.sphere_polarizability(C.SPHERE["a"], _sphere_mu_p(f, B_in)), h0)
        assert C.rel(C.Z(row) - C.Z(rv), exact) < TOL_SPHERE, (f, C.Z(row) - C.Z(rv), exact)
        assert row["power_balance_rel"] < TOL_POWER_BALANCE, row


def test_sphere_along_its_bias_on_the_linear_path(solve):
    """Runs on the base tree: a linear sphere (mu_r 3.6, the real part of mu_p at the bias) in the same background
    against the same closed form. Part of TOL_SPHERE (no eddy currents)."""
    r = solve(C.sphere_loop(C.linear(3.6), SPHERE_FREQS, B0=SPHERE_B0, coil=False))
    vac = solve(C.sphere_loop(None, SPHERE_FREQS, B0=SPHERE_B0, coil=False))
    h0 = loop_h0(vac)
    for row, rv in zip(C.rows(r), C.rows(vac)):
        f = row["f_Hz"]
        e = C.rel(C.Z(row) - C.Z(rv), ref.loop_impedance_change(f, ref.sphere_polarizability(C.SPHERE["a"], 3.6), h0))
        print(f"\nsphere linear 3.6 in the background, f {f:.0e}: {e:.2e}")
        assert e < TOL_SPHERE


@pytest.mark.parametrize("B0", [1.0])
def test_legacy_sphere_full_wave_keeps_the_secant(solve, B0):
    """Runs on the base tree. A legacy knee sphere (mu_r 1000, B_sat 2 T) in a 1 T background: interior bias
    2.332 T (closed form, N = 1/3), secant mu_s,r = 2.332 / (mu0 H_in) = 6.98; the full wave of the TE readout keeps
    the secant: dZ = dZ of a linear sphere of mu_s,r on the same mesh. Plant: the unbiased mu_r (1000: the response
    moves from 0.67 to 1.0)."""
    B_in = 2.332
    mu_s = B_in / ((3 * B0 - B_in) / 2)
    r = solve(C.sphere_loop(C.KNEE, SPHERE_FREQS, B0=B0, coil=False))
    lin = solve(C.sphere_loop(C.linear(mu_s), SPHERE_FREQS, B0=B0, coil=False))
    vac = solve(C.sphere_loop(None, SPHERE_FREQS, B0=B0, coil=False))
    reports_nothing_new(r)
    for row, rl, rv in zip(C.rows(r), C.rows(lin), C.rows(vac)):
        e = C.rel(C.Z(row) - C.Z(rv), C.Z(rl) - C.Z(rv))
        print(f"\nlegacy knee sphere B0 {B0}: dZ against the linear sphere at mu_s,r {mu_s:.3f}: {e:.2e}")
        assert e < TOL_LEGACY_SPHERE, e


# ------------------------------------------------------------------- the sleeve: Gamma with iron on the field side
SLEEVE_MU_T = 30.0 + 30.0j      # |mu|^2 / Re(mu)^2 = 2: H from the real part would double Gamma


def test_sleeve_gamma_and_loss_across_the_bias(solve):
    """The ring in a sleeve inside a toroidal bias winding, TE readout: transverse everywhere, mu_t complex.
    dZ against the straight-wire closed form with complex mu_t; the wire's Gamma (the sleeve on its field side, H the
    operator's nu B) equals the vacuum sleeve's within the straight-wire model error (H = I/(2 pi rho) for any mu(rho));
    power balance with the sleeve's magnetic loss. Plants: H = B / Re(mu) (Gamma x2), H = B / (mu0 mu_r initial)
    (Gamma x (|mu|/1e4)^2), the parallel value (3: dZ 40x off)."""
    NI = C.sleeve_NI(300.0)
    r, vac = solve(C.sleeve(C.obj(3.0, SLEEVE_MU_T), NI)), solve(C.sleeve(C.VACUUM, NI))
    reports_reversible(r)
    s = C.SLEEVE
    for row, rv in zip(C.rows(r), C.rows(vac)):
        f = row["f_Hz"]
        exact = ref.sleeve_dZ(f, s["R"], s["rho_w"], s["rho_i"], SLEEVE_MU_T)
        assert C.rel(C.Z(row) - C.Z(rv), exact) < TOL_SLEEVE, (f, C.Z(row) - C.Z(rv), exact)
        assert C.rel(row["surface_Gamma"]["wire"], rv["surface_Gamma"]["wire"]) < TOL_SLEEVE_GAMMA
        assert row["power_balance_rel"] < TOL_POWER_BALANCE, row


def test_sleeve_on_the_linear_path(solve):
    """Runs on the base tree: the linear sleeve (mu_r 30) against the straight-wire closed form and the vacuum
    sleeve's Gamma. Sets TOL_SLEEVE and TOL_SLEEVE_GAMMA."""
    NI = C.sleeve_NI(300.0)
    r, vac = solve(C.sleeve(C.linear(30.0), NI)), solve(C.sleeve(C.VACUUM, NI))
    s = C.SLEEVE
    for row, rv in zip(C.rows(r), C.rows(vac)):
        f = row["f_Hz"]
        e = C.rel(C.Z(row) - C.Z(rv), ref.sleeve_dZ(f, s["R"], s["rho_w"], s["rho_i"], 30.0))
        g = C.rel(row["surface_Gamma"]["wire"], rv["surface_Gamma"]["wire"])
        print(f"\nsleeve linear 30, f {f:.0e}: dZ {e:.2e}, Gamma {g:.2e}")
        assert e < TOL_SLEEVE and g < TOL_SLEEVE_GAMMA


# ------------------------------------------------- low frequency: the quasi-static problem with the same data
MQS_FREQ = 5.0e5     # k R about 1e-3 for these designs (asserted)
MQS_CASES = {
    "core_mixed": lambda m: C.core_mixed(m, 0.5, [MQS_FREQ]),          # bias of every orientation (2x2 tensor)
    "ring_core_toroidal": lambda m: C.ring_core(m, C.ring_core_NI(300.0), freqs=[2.0e5]),
    "sphere_background": lambda m: C.sphere_loop(m, [MQS_FREQ / 4], B0=SPHERE_B0, coil=False),
}


@pytest.mark.parametrize("case", MQS_CASES)
def test_low_frequency_full_wave_is_the_quasi_static_reversible_model(solve, case):
    """Real reversible data, constant in f and B (mu_p 3, mu_t 30): at k R = 1e-3 the full
    wave's L and surface Gamma equal the quasi-static pickup problem's (model `reversible`), a different code
    path in the same engine, including the full 2x2 tensor of a bias of every orientation (core_mixed) and Gamma with
    iron on the field side (the copper ring). Plants: a wrong or non-symmetric 2x2 tensor; Gamma's H with another
    operator than the solve's."""
    doc = MQS_CASES[case](C.obj(3.0, 30.0))
    r = solve(doc)
    reports_reversible(r)
    assert r.data["pickup"]["small_signal"]["fe"]["model"] == "reversible"
    row = C.rows(r)[0]
    assert row["k_R"] < 1.5e-3, row["k_R"]
    assert abs(row["L_over_MQS"] - 1) < TOL_MQS_L, row["L_over_MQS"]
    for k, v in r.data["pickup"]["losses"]["surfaces"].items():
        assert C.rel(row["surface_Gamma"][k], v["Gamma"]) < TOL_MQS_GAMMA, (k, row["surface_Gamma"][k], v["Gamma"])


@pytest.mark.parametrize("case", MQS_CASES)
def test_low_frequency_limit_on_the_linear_path(solve, case):
    """Runs on the base tree: the same designs with a linear material (mu_r 10). Sets TOL_MQS_L and TOL_MQS_GAMMA."""
    r = solve(MQS_CASES[case](C.linear(10.0)))
    row = C.rows(r)[0]
    eg = max([C.rel(row["surface_Gamma"][k], v["Gamma"]) for k, v in r.data["pickup"]["losses"]["surfaces"].items()]
             or [0.0])
    print(f"\nlow-frequency limit, linear, {case}: k R {row['k_R']:.2e}, L/L_MQS - 1 {row['L_over_MQS'] - 1:.2e}, "
          f"Gamma {eg:.2e}")
    assert row["k_R"] < 1.5e-3
    assert abs(row["L_over_MQS"] - 1) < TOL_MQS_L and eg < TOL_MQS_GAMMA


# ------------------------------------------------------------------------- the static state's marks
def test_full_wave_is_marked_when_the_static_solve_did_not_converge(solve):
    """The bias tensor comes from the static state, so a full wave on a non-converged static
    solve carries the mark of a non-converged state (the block's `status`, or `static_status` beside a status of its own), and the sweep is
    still reported."""
    doc = C.core_mixed(C.obj(3.0, 30.0), 0.5, [MQS_FREQ])
    doc["solver"] = {"static": {"max_iterations": 1}}
    r = solve(doc)
    fw = r.data["fullwave"]
    assert r.data.get("status") == "not_converged", r.data.get("status")
    assert "not_converged" in (fw.get("status"), fw.get("static_status")), {k: fw.get(k) for k in
                                                                            ("status", "static_status")}
    assert C.rows(r)


# ------------------------------------------------------------------ fw2d: the imported-mesh 2D engine
FW2D_FREQS = [5.0e7, 1.0e8]
# The quick validation of tests/test_comsol_import2d.py matches the vacuum line to 1e-4 on this mesh; measured for the
# legacy filled line (mu_r 4) on the base tree: 8.2e-6, 7.7e-6; 1e-4.
TOL_FW2D = 1e-4


def _fw2d_line(f, m, mu_r):
    k = 2 * math.pi * f / ref.C0 * np.sqrt(mu_r + 0j)
    return -1j * ref.coax_Zc(m["a"], m["b"], mu_r) * np.tan(k * m["l"])


def test_legacy_fw2d_keeps_the_unbiased_mu_r(tmp_path):
    """Runs on the base tree. The imported-mesh engine has no static field: a legacy knee material uses its
    mu_r (4): the shorted line filled with mu_r 4 (Z = -i Zc tan(k l)). Plant: iron at mu0 in fw2d."""
    mat = dict(C.KNEE, mu_r=4.0)
    d, m = C.fw2d_coax(mat, tmp_path / "legacy", FW2D_FREQS)
    r = axmp.Design(d).solve(workdir=str(tmp_path / "legacy"), verbose=0)
    for row in C.rows(r):
        e = C.rel(C.Z(row), _fw2d_line(row["f_Hz"], m, 4.0))
        print(f"\nfw2d legacy knee mu_r 4, f {row['f_Hz']:.0e}: {e:.2e}")
        assert e < TOL_FW2D
    assert "small_signal" not in r.data["fullwave"]


def test_object_law_without_a_static_field(tmp_path):
    """An object law in the imported-mesh engine (rf_only, no static field) takes its data at B = 0 (isotropic data
    here): the line is the lossy line of mu(f)."""
    mu = lambda f, B=0.0: complex(ref.debye(f, 5.0, 3.0, 8.0e7))  # noqa: E731
    # the data's rows are the swept frequencies: a sweep must lie within the rows (law.reversible_data_required)
    d, m = C.fw2d_coax(C.obj(mu, mu, f_rows=FW2D_FREQS), tmp_path / "obj", FW2D_FREQS)
    r = axmp.Design(d).solve(workdir=str(tmp_path / "obj"), verbose=0)
    for row in C.rows(r):
        assert C.rel(C.Z(row), _fw2d_line(row["f_Hz"], m, mu(row["f_Hz"]))) < TOL_FW2D, row


def test_fw2d_impedance_group_of_an_object_law_takes_its_zero_bias_data(tmp_path):
    """An impedance group made of an object law (the line's walls) takes its data at B = 0 in the Robin coefficient:
    isotropic real data mu_r 4 with copper's conductivity give the walls of a linear material of 4 (the same operator,
    Z to round-off), and fullwave.small_signal lists the material with its groups and no region."""
    import sys
    sys.path.insert(0, str(C.ROOT / "benchmarks"))
    import fw2d_validation as V

    def walls(material, wd):
        d, _ = V.build("coax", wd, n=(4, 30), termination="pec", walls="impedance")
        d["materials"]["copper_ibc"] = copy.deepcopy(material)
        d["fullwave"]["frequencies"] = list(FW2D_FREQS)
        return axmp.Design(d).solve(workdir=str(wd), verbose=0)

    obj = walls(C.obj(4.0, 4.0, f_rows=FW2D_FREQS, sigma_S_m=V.SIGMA_CU), tmp_path / "obj")
    lin = walls(C.linear(4.0, sigma_S_m=V.SIGMA_CU), tmp_path / "lin")
    for ro, rl in zip(C.rows(obj), C.rows(lin)):
        print(f"\nfw2d object-law walls against linear, f {ro['f_Hz']:.0e}: {C.rel(C.Z(ro), C.Z(rl)):.2e}")
        assert C.rel(C.Z(ro), C.Z(rl)) < TOL_SAME_OPERATOR, (ro, rl)
    ss = obj.data["fullwave"]["small_signal"]["copper_ibc"]
    assert ss["boundary_groups"] == ["wall_inner", "wall_outer"], ss
    assert ss["regions"] == [] and ss["dispersive"] is False, ss
    assert "small_signal" not in lin.data["fullwave"]
