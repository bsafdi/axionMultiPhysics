"""The full-wave permeability at walls, in Psi and in enclosed cavities (docs/design_format.md, "Full wave" under
"Tabulated B-H law"):

* the surface-loss factor Gamma takes the tangential part of H = nu B on an object law's field side, where the bias is
  oblique to the wall and nu B has a normal part (2D: the copper triangle of the small-signal tests; 3D: a copper
  triangle in the biased core);
* the TM Psi takes the full-wave permeability at leading order, as Z does (the MQS sums at mu(omega));
* a TM cavity enclosed by conductors keeps the MQS field's total flux, with complex weights when an object law fills
  part of it: the multipliers' work is a named term of the power balance (constraint_power_W);
* the 3D bias from a background, and the 3D wall bias.

References: the engine's quasi-static pickup problem with the same data (its Gamma pinned tangential by
tests/test_small_signal_axi.py); linear designs of the swept value on the same mesh; the two-stub closed form; the
axisymmetric engine for 3D.
"""
from __future__ import annotations

import copy
import os

import numpy as np
import pytest

import axionmultiphysics as axmp

import _fullwave_permeability_cases as C

ref = C.ref
MU0 = ref.MU0
needs_3d = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")
slow = pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="3D full-wave solves; set AXMP_SLOW=1")


# ------------------------------------------------------------------ Gamma on a wall oblique to the bias (2D)
NOTCH = [(0.07, 0.0), (0.09, 0.0), (0.08, 0.01)]   # a copper triangle, two faces at 45 degrees to an axial bias
MU_P, MU_T = 3.0, 30.0
# Low-frequency full wave against the quasi-static pickup problem (tests/test_fullwave_permeability_axi.py,
# TOL_MQS_GAMMA: 1.3e-6 .. 4.2e-6 measured with linear material, the (k R)^2 correction).
TOL_MQS_GAMMA = 5e-5


def _notch(material, freqs):
    return {"schema": C.SCHEMA, "name": "fw_notch",
            "description": "a copper triangle in an iron block in a uniform axial bias, with a pickup ring",
            "materials": {"fe": copy.deepcopy(material)},
            "regions": [{"name": "block", "shape": {"rect": {"r": [0.05, 0.11], "z": [-0.04, 0.04]}}, "material": "fe",
                         "mesh_size": 0.002, "surface_size": 0.001},
                        {"name": "notch", "shape": {"polygon": {"points": [list(p) for p in NOTCH]}},
                         "material": "copper", "mesh_size": 0.001, "surface_size": 0.001},
                        {"name": "ring", "shape": {"rect": {"r": [0.15, 0.155], "z": [-0.005, 0.005]}},
                         "material": "nb", "mesh_size": 0.0025}],
            "superconductors": [{"body": "ring", "azimuthal_slit": True}],
            "background": {"type": "uniform", "Bz": 1.5},
            "pickup": {"type": "azimuthal", "conductor": "ring"},
            "fullwave": {"frequencies": [float(f) for f in freqs]},
            "mesh": C._mesh2d(surface=0.005, radius=0.5)}


def _normal_share(res, n_per_face=200):
    """The normal part's share of int |H|^2 over the triangle's faces, H = nu B_pick with the data's tensor at the sampled
    static field, just inside the iron (the premise: it must be sizeable for the test to see the projection)."""
    xg, wg = np.polynomial.legendre.leggauss(n_per_face)
    cen = np.mean(np.asarray(NOTCH), axis=0)
    tot = tot_n = 0.0
    for k in range(3):
        a, b = np.asarray(NOTCH[k]), np.asarray(NOTCH[(k + 1) % 3])
        t = b - a
        length = float(np.linalg.norm(t))
        n = np.array([t[1], -t[0]]) / length
        if np.dot(n, 0.5 * (a + b) - cen) < 0:
            n = -n
        pts = 0.5 * (a + b)[None, :] + 0.5 * xg[:, None] * t[None, :] + 1e-7 * n[None, :]
        S = res.sample(pts[:, 0], pts[:, 1])
        for i in range(n_per_face):
            B0 = np.array([S["Br"][i], S["Bz"][i]])
            e = B0 / np.linalg.norm(B0)
            nu = (np.eye(2) - np.outer(e, e)) / MU_T + np.outer(e, e) / MU_P   # relative reluctivity, r-z plane
            H = nu @ np.array([S["pickup_Br"][i], S["pickup_Bz"][i]])
            dA = 2 * np.pi * pts[i, 0] * 0.5 * length * wg[i]
            tot += float(np.vdot(H, H).real) * dA
            tot_n += abs(H @ n) ** 2 * dA
    return tot_n / tot


def test_te_gamma_takes_the_tangential_field_on_an_oblique_wall(tmp_path):
    """The copper triangle in iron biased to about 1.5 T along z, read by the ring (TE), reversible data mu_p 3, mu_t 30
    constant: at k R = 1e-3 the full wave's Gamma of the triangle equals the quasi-static pickup problem's, which takes
    the tangential H (and is pinned to it by the small-signal tests), while the normal part of H at the oblique faces
    is a sizeable share of |H|^2 (premise). Plant: the projection dropped."""
    res = axmp.Design(_notch(C.obj(MU_P, MU_T), [3.0e5])).solve(tmp_path / "notch", verbose=0)
    row = C.rows(res)[0]
    assert row["k_R"] < 1.5e-3, row["k_R"]
    g_fw, g_mqs = row["surface_Gamma"]["notch"], res.data["pickup"]["losses"]["surfaces"]["notch"]["Gamma"]
    share = _normal_share(res)
    print(f"\nnotch: full wave {g_fw:.8e}, pickup {g_mqs:.8e}, rel {C.rel(g_fw, g_mqs):.2e}; normal share {share:.3e}")
    assert share > 0.05, share
    assert C.rel(g_fw, g_mqs) < TOL_MQS_GAMMA, (g_fw, g_mqs)


# ------------------------------------------------------------------ Psi at leading order (2D TM)
def _mu_t_rows(f, B=0.0):
    """Real transverse data that fall with the frequency: 900 at the lowest row (read by the quasi-static pickup),
    400 at 1e5 Hz (swept)."""
    return {1.0e2: 900.0, 1.0e3: 800.0, 1.0e4: 600.0, 1.0e5: 400.0, 1.0e6: 300.0}[f]


PSI_ROWS = [1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6]
# Two designs of the same law (the same static state) whose data agree at the swept 1e5 Hz (400) and differ at the
# lowest row, which the quasi-static pickup reads (900 against 400): the same TM operator and MQS field, the first
# design's MQS sums corrected from 900 to 400 at every quadrature point of the core. Measured: Z 1.7e-14, Psi 1.3e-14,
# the background's volume term 4.7e-14 (round-off); 1e-10 leaves room for the order of threaded sums.
TOL_PSI = 1e-10


def test_tm_psi_takes_the_full_wave_permeability_at_leading_order(tmp_path):
    """The ring core in a coax over a poloidal bias (0.2 T background), TM readout: the core sees mu_t. Data that fall
    from 900 at the lowest row (the quasi-static pickup's value, and so its Psi_MQS) to 400 at the swept 1e5 Hz give the
    Z, the Psi and the background's part of Psi of data that are 400 at every row, although the two designs'
    quasi-static Psi differ (premise). The static states are the same (one law), so Psi, which reads the static field,
    is compared like for like. Plant: the leading-term correction of Psi dropped."""
    falling = axmp.Design(C.ring_core(C.obj(40.0, _mu_t_rows, f_rows=PSI_ROWS), 0.0, B0=0.2, freqs=[1.0e5]))
    flat = axmp.Design(C.ring_core(C.obj(40.0, 400.0, f_rows=PSI_ROWS), 0.0, B0=0.2, freqs=[1.0e5]))
    ro, rl = falling.solve(tmp_path / "falling", verbose=0), flat.solve(tmp_path / "flat", verbose=0)
    a, b = C.rows(ro)[0], C.rows(rl)[0]
    psi_o, psi_l = complex(a["Psi_re"], a["Psi_im"]), complex(b["Psi_re"], b["Psi_im"])
    vol_o = complex(a["Psi_background"]["volume"]["re"], a["Psi_background"]["volume"]["im"])
    vol_l = complex(b["Psi_background"]["volume"]["re"], b["Psi_background"]["volume"]["im"])
    mqs = C.rel(ro.data["coupling"]["Psi_SI_H_T_m2"], rl.data["coupling"]["Psi_SI_H_T_m2"])
    print(f"\nPsi: Z {C.rel(C.Z(a), C.Z(b)):.2e}, Psi {C.rel(psi_o, psi_l):.2e}, background volume "
          f"{C.rel(vol_o, vol_l):.2e}; the quasi-static Psi differ by {mqs:.2e}")
    assert mqs > 1e3 * TOL_PSI, mqs     # premise: the correction carries the difference
    assert C.rel(C.Z(a), C.Z(b)) < TOL_PSI, (C.Z(a), C.Z(b))
    assert C.rel(psi_o, psi_l) < TOL_PSI, (psi_o, psi_l)
    assert C.rel(vol_o, vol_l) < TOL_PSI, (vol_o, vol_l)


# ------------------------------------------------------------------ an enclosed cavity with unlike stubs (2D TM)
COAX_MU_T = (4.4, 3.6, 3.0e8)
COAX_F_ROWS = [5.0e7, 7.0e7, 7.6e7, 7.9e7, 8.2e7, 8.5e7, 8.8e7, 9.4e7, 1.1e8]
COAX_FREQS = COAX_F_ROWS[1:-1]
# Z against the two-stub closed form: the filled coax's tolerance (tests/test_fullwave_permeability_axi.py, TOL_COAX;
# measured: 1.8e-3 .. 2.5e-3 for these unlike stubs).
TOL_COAX = 2e-2


def _coax_mu_t(f, B=0.0):
    return complex(ref.debye(f, *COAX_MU_T))


# The data of the unlike-stub test: the filled coax's rows, and below them a row at 1 MHz far from the swept values (20,
# against 4.3 .. 4.4 at 70-94 MHz). The quasi-static pickup reads that lowest row, so the MQS field's flux changes much
# between it and mu(f): the constraint's right-hand side carries that change. The swept frequencies are rows, so the
# data there are the Debye law's whatever the interpolant.
UNLIKE_ROWS = [1.0e6] + COAX_F_ROWS


def _unlike_mu_t(f, B=0.0):
    return 20.0 if f == 1.0e6 else _coax_mu_t(f)


def test_enclosed_cavity_with_unlike_stubs_balances_with_the_constraint_work(tmp_path):
    """The sealed coax with only the long stub filled (the short one vacuum), poloidal bias, TM, the quasi-static
    pickup's permeability (the lowest row) far from the swept one: the flux constraint's right-hand side, the change of
    the MQS field's flux, is not zero. Z matches two shorted lines in parallel; the power
    balance closes to round-off with the multipliers' work as its own term (constraint_power_W), which is a discretization
    residual of 3e-5 .. 7e-5 of the input here (premise: it is resolved, and it would break a balance without it)."""
    doc = C.filled_coax(C.obj(50.0, _unlike_mu_t, f_rows=UNLIKE_ROWS), COAX_FREQS)
    doc["regions"] = [r for r in doc["regions"] if r["name"] != "fill2"]
    res = axmp.Design(doc).solve(tmp_path / "coax", verbose=0)
    g = C.COAX
    for row in C.rows(res):
        f = row["f_Hz"]
        z1 = ref.two_stub_port(f, g["a"], g["b"], g["g"], g["l1"], g["l2"], _coax_mu_t(f))["Z1"]
        z2 = ref.two_stub_port(f, g["a"], g["b"], g["g"], g["l1"], g["l2"], 1.0)["Z2"]
        exact = z1 * z2 / (z1 + z2)
        pin = 0.5 * row["Z_re_ohm"]
        share = abs(row["constraint_power_W"]) / pin
        print(f"\nunlike stubs f {f:.3e}: Z {C.rel(C.Z(row), exact):.2e}, balance {row['power_balance_rel']:.2e}, "
              f"constraint work / input {share:.2e}")
        assert C.rel(C.Z(row), exact) < TOL_COAX, (f, C.Z(row), exact)
        assert row["power_balance_rel"] < 1e-8, row
        assert 1e-7 < share < 1e-3, share
        assert C.rel(row["constraint_power_share"], row["constraint_power_W"] / pin) < 1e-12, row
        assert C.rel(row["R_bulk_ohm"] + 2 * row["constraint_power_W"], row["Z_re_ohm"]) < 1e-8, row
    assert not [w for w in res.data["warnings"] if "flux-constraint" in w], res.data["warnings"]


def test_constraint_work_above_its_level_is_warned(tmp_path):
    """The same cavity at element order 1: the constraint's work is 2.4e-2 .. 3.5e-2 of the input (measured), above the
    warning's level of 1e-3, and one warning names it (on the second-order mesh above, 4.6e-5 .. 7.1e-5: none)."""
    doc = C.filled_coax(C.obj(50.0, _unlike_mu_t, f_rows=UNLIKE_ROWS), COAX_FREQS)
    doc["regions"] = [r for r in doc["regions"] if r["name"] != "fill2"]
    doc["mesh"]["order"] = 1
    res = axmp.Design(doc).solve(tmp_path / "coax", verbose=0)
    shares = [row["constraint_power_share"] for row in C.rows(res)]
    print(f"\nconstraint work / input at order 1: {min(map(abs, shares)):.2e} .. {max(map(abs, shares)):.2e}")
    assert max(map(abs, shares)) > 1e-3, shares
    warned = [w for w in res.data["warnings"] if "flux-constraint" in w]
    assert len(warned) == 1 and "constraint_power_share" in warned[0], res.data["warnings"]


# ------------------------------------------------------------------ 3D: bias from a background, wall bias
TOL_3D2D = 0.15             # tests/test_fullwave_permeability_3d.py (linear cores: 2.8e-2 .. 7.1e-2)
TOL_GAMMA_RATIO_3D2D = 0.25
# A weak static law (relative permeability 2, so the core's static field is about the background's plus a reaction of
# the same order) and data that depend strongly on |B| along the bias (mu_p 6+1i at 0.2 T, 2+1i at 0.5 T): a bias
# without the background's part would be the reaction alone, about 0.2 T against 0.5 T, and change mu_p threefold.
WEAK_H = [0.0, 1.0e4, 1.0e5, 3.0e5, 1.0e6]
WEAK_B = [float(f"{2 * MU0 * h:.12g}") for h in WEAK_H]
WEAK_COLS = [0.0, 1.0e-4, 0.2, 0.5, 1.0]


def _weak_law(mu_p_cols, mu_t):
    def tab(cols):
        return ref.table([1.0e6, 1.0e8], WEAK_COLS, [cols, cols])
    z = (mu_p_cols[1] + 2 * mu_t) / 3
    bh = {"law": "table", "H_A_m": WEAK_H, "B_T": WEAK_B, "curve": "normal",
          "source": "a linear law of relative permeability 2, tabulated",
          "small_signal": {"model": "reversible", "mu_r_parallel": tab([z] + list(mu_p_cols[1:])),
                           "mu_r_transverse": tab([z] + [mu_t] * (len(WEAK_COLS) - 1))}}
    return {"kind": "iron", "bh": bh}


MU_P_COLS = [None, 6.0 + 1.0j, 6.0 + 1.0j, 2.0 + 1.0j, 2.0 + 1.0j]
MU_T3 = 30.0 + 5.0j
# a copper triangle in the core in place of the disk: two faces at 45 degrees to the axial bias (H = nu B has a normal
# part there)
TRIANGLE = [[0.06, 0.06], [0.08, 0.06], [0.07, 0.07]]


def _background_core(material, three_d, triangle=False):
    d = C.biased_core(material, three_d=three_d)
    d.pop("windings")
    d["regions"] = [r for r in d["regions"] if r["name"] != "coil"]
    d["background"] = {"type": "uniform", "Bz": 0.3}
    if triangle:
        for r in d["regions"]:
            if r["name"] == "disk":
                r["solid"]["revolve"]["profile"] = {"polygon": {"points": TRIANGLE}}
    return d


@needs_3d
@slow
def test_3d_bias_from_a_background_and_the_wall_bias(tmp_path):
    """The biased core with its bias from a uniform background (0.3 T along z, no coil), a weak static law and data
    that depend on |B| and on the direction (mu_p falls threefold from 0.2 to 0.5 T; mu_t 30+5i): the 3D dZ equals the
    axisymmetric engine's (the 3D bias adds the background to curl A_lab), and the copper disk's Gamma relative to a
    linear core of 10 agrees between the engines (the wall's bias). Premise: zero bias (the data's isotropic B = 0
    value) moves the 2D dZ by more than 3 TOL_3D2D. Plants: the 3D bias without the background (dZ off by 2); the 3D
    wall bias zero (the Gamma ratio off by 15)."""
    ranks = int(os.environ.get("AXMP_TEST_RANKS", "1"))
    z0 = (MU_P_COLS[1] + 2 * MU_T3) / 3
    out = {}
    for name, mat in (("obj", _weak_law(MU_P_COLS, MU_T3)), ("lin", C.linear(10.0)), ("vac", None),
                      ("iso", _weak_law([None] + [z0] * 4, z0))):
        for three_d in (True, False):
            if name == "iso" and three_d:
                continue
            kw = {"mpi_ranks": ranks} if three_d else {}
            out[name, three_d] = axmp.Design(_background_core(mat, three_d)).solve(
                tmp_path / f"{name}_{three_d}", verbose=0, **kw)

    def dz(name, three_d):
        return C.Z(C.rows(out[name, three_d])[0]) - C.Z(C.rows(out["vac", three_d])[0])

    def gamma_ratio(three_d):
        return C.rows(out["obj", three_d])[0]["surface_Gamma"]["disk"] / C.rows(out["lin", three_d])[0]["surface_Gamma"]["disk"]

    e_dz, premise = C.rel(dz("obj", True), dz("obj", False)), C.rel(dz("iso", False), dz("obj", False))
    e_g = C.rel(gamma_ratio(True), gamma_ratio(False))
    print(f"\nbackground bias: dZ 3D/2D {e_dz:.3e} (zero bias in 2D: {premise:.3e}); Gamma ratio 3D/2D {e_g:.3e} "
          f"({gamma_ratio(True):.4f} against {gamma_ratio(False):.4f}); max bias 3D "
          f"{out['obj', True].data['fullwave']['small_signal']['fe']['max_bias_T']:.3f} T, 2D "
          f"{out['obj', False].data['fullwave']['small_signal']['fe']['max_bias_T']:.3f} T")
    assert premise > 3 * TOL_3D2D, premise
    assert e_dz < TOL_3D2D, (dz("obj", True), dz("obj", False))
    assert e_g < TOL_GAMMA_RATIO_3D2D, (gamma_ratio(True), gamma_ratio(False))
    assert "background" in out["obj", True].data["fullwave"]["small_signal"]["fe"]["static_field"]


# 3D full wave against the 3D quasi-static pickup problem on the same mesh, at k R 4.6e-3: the (k R)^2 correction is
# 2e-5, the rest is the two formulations' difference (E with H = nu curl E / (i omega), A with H = K curl A) on the
# faceted order-1 triangle: measured 4.0e-2. The plant without the projection moves the full wave's Gamma by 0.61 (the
# normal share), so the ceiling decides: 0.1 (2.5x the measured value, 6x below the plant).
TOL_GAMMA_FW_MQS_3D = 0.1


@needs_3d
@slow
def test_3d_gamma_takes_the_tangential_field_on_an_oblique_wall(tmp_path):
    """A copper triangle in the background-biased core (two faces at 45 degrees to the axial bias), real anisotropic data
    (mu_p 3, mu_t 30, the same at every row, so the quasi-static and the full-wave operators are one): the 3D full wave's
    Gamma of the triangle equals the 3D pickup problem's, which takes the tangential part of H on an object law's side.
    Plant: the projection dropped from the 3D surface losses."""
    ranks = int(os.environ.get("AXMP_TEST_RANKS", "1"))
    mat = _weak_law([None, 3.0, 3.0, 3.0, 3.0], 30.0)
    doc = _background_core(mat, True, triangle=True)
    doc["fullwave"]["frequencies"] = [1.0e6]
    res = axmp.Design(doc).solve(tmp_path / "tri", verbose=0, mpi_ranks=ranks)
    row = C.rows(res)[0]
    g_fw = row["surface_Gamma"]["disk"]
    g_mqs = res.data["pickup"]["losses"]["surfaces"]["disk"]["Gamma"]
    print(f"\n3D triangle: full wave {g_fw:.6e}, pickup {g_mqs:.6e}, rel {C.rel(g_fw, g_mqs):.3e}, k R {row['k_R']:.2e}")
    assert C.rel(g_fw, g_mqs) < TOL_GAMMA_FW_MQS_3D, (g_fw, g_mqs)
