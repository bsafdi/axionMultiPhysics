"""Independent reference of the analytic, expression, temperature and effective B-H laws (``"bh": {"law": ...}``).

The laws are specified in docs/design_format.md and in the design detail of the change that adds them. This module
evaluates, in 50-digit arithmetic (mpmath), what the C++ laws must give at chosen flux densities B: H(B), dH/dB, the
energy density w(B) = int_0^B H db, and the conditioning d ln H / d ln B (which bounds the relative accuracy any
double-precision inversion of B(H) can reach). It uses only the closed forms of the laws, independent root finding
(mpmath.findroot with a bracketing solver) and independent quadrature (mpmath.quad, tanh-sinh), never the scheme of the
implementation:

* the H-driven families M(H): Langevin L(x) = coth x - 1/x (Langevin 1905), Brillouin B_J(x) = p coth(p x) - q coth(q x)
  with p = (2J+1)/(2J), q = 1/(2J) (Brillouin 1927), tanh, Froehlich-Kennelly x/(1 + x) (Froehlich 1881, Kennelly
  1891) and (2/pi) atan x; B = mu0 (H + M(H)), inverted for H; w = H B - int_0^H B dh;
* the B-driven laws: Brauer's reluctivity nu = k1 exp(k2 B^2) + k3 (Brauer 1975) and Marrocco's
  nu = nu0 (eps + (c - eps) B^(2 alpha)/(B^(2 alpha) + tau)) (Marrocco 1977), each continued with slope 1/mu0 from the
  point where dH/dB reaches 1/mu0 (the cut, found here by root finding on the derivative); the smooth knee and the knee;
* expression laws, written here a second time as Python functions of the same formulas (B-driven: H or nu of |B|;
  H-driven: B or M of |H|), with the cut where the differential permeability reaches mu0 and, without a cut, the
  saturation continuation beyond the range (dH/dB rising linearly to 1/mu0 over a tenth of the range end in B);
* temperature families: M interpolated linearly in T at fixed H, i.e. B(H) = (1 - theta) B_i(H) + theta B_j(H), then
  inverted;
* effective curves for time-harmonic problems (simple and average energy for sinusoidal H: G. Paoli, O. Biro and
  G. Buchgraber, IEEE Trans. Magn. 34 (1998) 2625, and their duals for sinusoidal B; first harmonic: the describing
  function), by quadrature over the phase.

``python tests/reference/bh_law_families_reference.py --write`` writes cpp/tests/data/bh_law_families_reference.json,
which cpp/tests/test_bh_law_families.cpp reads; tests/test_bh_law_families_grammar.py checks that the file is this
module's output (it needs mpmath, which the gate's environments may lack: the check is skipped there). Never edit the
file by hand.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mpmath as mp

mp.mp.dps = 50
MU0 = 1.25663706212e-6  # H/m, as cpp/include/axionmultiphysics/units.hpp
EPS = 2.0 ** -52
MP_MU0 = mp.mpf(MU0)  # the code's mu0 is this double exactly
NU_VAC = 1 / MP_MU0


def f(x) -> float:
    return float(x)


def root(F, lo, hi):
    """The root of an increasing or decreasing F on the bracket [lo, hi] (F(lo) and F(hi) of opposite signs or zero):
    regula falsi with the Illinois modification, to a relative width of 10^-(dps - 8) (independent of the C++
    implementation's Newton loop)."""
    lo, hi = mp.mpf(lo), mp.mpf(hi)
    flo, fhi = F(lo), F(hi)
    if flo == 0:
        return lo
    if fhi == 0:
        return hi
    if (flo > 0) == (fhi > 0):
        raise ValueError(f"no sign change on [{lo}, {hi}]: {flo}, {fhi}")
    tol = mp.mpf(10) ** (-(mp.mp.dps - 8))
    side = 0
    for _ in range(2000):
        x = (lo * fhi - hi * flo) / (fhi - flo)
        if not (lo < x < hi):
            x = (lo + hi) / 2
        fx = F(x)
        if fx == 0:
            return x
        if (fx > 0) == (fhi > 0):
            hi, fhi = x, fx
            if side == 1:
                flo /= 2
            side = 1
        else:
            lo, flo = x, fx
            if side == -1:
                fhi /= 2
            side = -1
        if hi - lo <= tol * max(abs(hi), abs(lo)):
            return (lo + hi) / 2
    raise ValueError("root: no convergence")


# ------------------------------------------------------------------------------------------------ H-driven families
def L(x):
    return mp.coth(x) - 1 / x if x != 0 else mp.mpf(0)


def dL(x):
    return 1 / x ** 2 - 1 / mp.sinh(x) ** 2 if x != 0 else mp.mpf(1) / 3


def family_M(kind: str, p: dict):
    """(M(H), M'(H), Phi(H) = int_0^H M) of an H-driven family, H >= 0, in mpmath."""
    Ms, a = mp.mpf(p["Ms_A_m"]), mp.mpf(p["a_A_m"])
    if kind == "langevin":
        return (lambda H: Ms * L(H / a), lambda H: Ms / a * dL(H / a),
                lambda H: Ms * a * mp.log(mp.sinh(H / a) / (H / a)) if H != 0 else mp.mpf(0))
    if kind == "brillouin":
        J = mp.mpf(p["J"])
        pp, qq = (2 * J + 1) / (2 * J), 1 / (2 * J)

        def BJ(x):
            return pp * mp.coth(pp * x) - qq * mp.coth(qq * x) if x != 0 else mp.mpf(0)

        def lam(y):
            return mp.log(mp.sinh(y) / y) if y != 0 else mp.mpf(0)
        return (lambda H: Ms * BJ(H / a),
                lambda H: Ms / a * (pp ** 2 * dL(pp * H / a) - qq ** 2 * dL(qq * H / a)),
                lambda H: Ms * a * (lam(pp * H / a) - lam(qq * H / a)))
    if kind == "tanh":
        return (lambda H: Ms * mp.tanh(H / a), lambda H: Ms / a / mp.cosh(H / a) ** 2,
                lambda H: Ms * a * mp.log(mp.cosh(H / a)))
    if kind == "froehlich_kennelly":
        return (lambda H: Ms * H / (a + H), lambda H: Ms * a / (a + H) ** 2,
                lambda H: Ms * (H - a * mp.log(1 + H / a)))
    if kind == "arctan":
        return (lambda H: 2 * Ms / mp.pi * mp.atan(H / a), lambda H: 2 * Ms / (mp.pi * a) / (1 + (H / a) ** 2),
                lambda H: 2 * Ms * a / mp.pi * ((H / a) * mp.atan(H / a) - mp.log(1 + (H / a) ** 2) / 2))
    raise ValueError(kind)


def family_params(kind: str, bh: dict) -> dict:
    """Ms and a from the user's keys (Js_T and mu_r_initial as the alternatives), in mpmath (the C++ code computes them
    in doubles; the tests compare at 1e-14)."""
    Ms = mp.mpf(bh["Ms_A_m"]) if "Ms_A_m" in bh else mp.mpf(bh["Js_T"]) / MP_MU0
    if "a_A_m" in bh:
        a = mp.mpf(bh["a_A_m"])
    else:
        chi0 = mp.mpf(bh["mu_r_initial"]) - 1
        coef = {"langevin": mp.mpf(1) / 3, "tanh": 1, "froehlich_kennelly": 1, "arctan": 2 / mp.pi}.get(kind)
        if kind == "brillouin":
            J = mp.mpf(bh["J"])
            coef = (J + 1) / (3 * J)
        a = coef * Ms / chi0
    out = {"Ms_A_m": Ms, "a_A_m": a}
    if kind == "brillouin":
        out["J"] = mp.mpf(bh["J"])
    return out


class HDriven:
    """A law given by B(H) (with B'(H)) on [0, H_top]; beyond B(H_top) the continuation given by `beyond`.
    w(B) = H B - int_0^H B dh."""

    def __init__(self, Bf, dBf, coenergy, H_top=None, beyond=None, M_sup=None):
        self.Bf, self.dBf, self.co, self.H_top, self.beyond, self.M_sup = Bf, dBf, coenergy, H_top, beyond, M_sup

    def H_of_B(self, B):
        B = mp.mpf(B)
        if B == 0:
            return mp.mpf(0)
        hi = B / MP_MU0 if self.H_top is None else min(B / MP_MU0, self.H_top)
        # M < M_sup strictly, so H > B/mu0 - M_sup; the bracket's lower end is moved below it by a relative 1e-20 so that
        # the sign change survives rounding where M is within 1e-50 of M_sup (tanh far in saturation)
        lo = mp.mpf(0) if self.M_sup is None else max(mp.mpf(0), (B / MP_MU0 - self.M_sup) * (1 - mp.mpf("1e-20")))
        return root(lambda h: self.Bf(h) - B, lo, hi) if hi > lo else lo

    def at(self, B):
        B = mp.mpf(B)
        if self.beyond is not None and B > self.beyond["B0"]:
            return self.beyond["at"](B)
        H = self.H_of_B(B)
        g = 1 / self.dBf(H) if H != 0 else 1 / self.dBf(mp.mpf(0))
        w = H * B - self.co(H)
        return H, g, w


def family_law(kind: str, bh: dict) -> tuple[HDriven, dict]:
    p = family_params(kind, bh)
    M, dM, Phi = family_M(kind, p)
    law = HDriven(lambda H: MP_MU0 * (H + M(H)), lambda H: MP_MU0 * (1 + dM(H)),
                  lambda H: MP_MU0 * (H * H / 2 + Phi(H)), M_sup=p["Ms_A_m"])
    info = {"mu_r_initial": 1 + dM(mp.mpf(0)), "J_saturation_T": MP_MU0 * p["Ms_A_m"], "Ms_A_m": p["Ms_A_m"],
            "a_A_m": p["a_A_m"], "dM": dM}
    return law, info


# ------------------------------------------------------------------------------------------------ B-driven laws
class BDriven:
    """A law given by H(B) with H'(B) on [0, B_c] (B_c = the cut or None) and the line of slope 1/mu0 beyond the cut,
    or a saturation blend beyond B_e. Energy by quadrature unless `energy` is given."""

    def __init__(self, Hf, dHf, energy=None, B_cut=None, B_e=None, blend_frac=mp.mpf("0.1")):
        self.Hf, self.dHf, self.energy, self.B_cut, self.B_e = Hf, dHf, energy, B_cut, B_e
        self.blend_frac = blend_frac

    def w_inside(self, B):
        if self.energy is not None:
            return self.energy(B)
        pts = [mp.mpf(0)] + [B * mp.mpf(k) / 8 for k in range(1, 9)]
        return mp.quad(self.Hf, pts)

    def at(self, B):
        B = mp.mpf(B)
        if self.B_cut is not None and B > self.B_cut:
            Bc = self.B_cut
            Hc, wc = self.Hf(Bc), self.w_inside(Bc)
            d = B - Bc
            return Hc + NU_VAC * d, NU_VAC, wc + Hc * d + NU_VAC * d * d / 2
        if self.B_e is not None and B > self.B_e:
            return blend(self.B_e, self.Hf(self.B_e), self.dHf(self.B_e), self.w_inside(self.B_e),
                         self.blend_frac * self.B_e, B)
        return self.Hf(B), self.dHf(B), self.w_inside(B)


def blend(Be, He, ge, we, LB, B):
    """The saturation continuation from (B_e, H_e, g_e): dH/dB rises linearly to 1/mu0 over [B_e, B_e + L_B]."""
    if B <= Be + LB:
        d = B - Be
        H = He + ge * d + (NU_VAC - ge) * d * d / (2 * LB)
        g = ge + (NU_VAC - ge) * d / LB
        w = we + He * d + ge * d * d / 2 + (NU_VAC - ge) * d ** 3 / (6 * LB)
        return H, g, w
    H1 = He + (ge + NU_VAC) * LB / 2
    w1 = we + He * LB + ge * LB * LB / 2 + (NU_VAC - ge) * LB * LB / 6
    d = B - (Be + LB)
    return H1 + NU_VAC * d, NU_VAC, w1 + H1 * d + NU_VAC * d * d / 2


def J_continued(Be, He, ge, LB):
    return Be - MP_MU0 * (He + (ge + NU_VAC) * LB / 2) + LB  # B - mu0 H at the blend end, constant beyond


def brauer_law(bh):
    k1, k2, k3 = (mp.mpf(bh[k]) for k in ("k1_m_H", "k2_1_T2", "k3_m_H"))
    Hf = lambda B: B * (k1 * mp.exp(k2 * B * B) + k3)  # noqa: E731
    dHf = lambda B: k1 * mp.exp(k2 * B * B) * (1 + 2 * k2 * B * B) + k3  # noqa: E731
    energy = lambda B: k1 * mp.expm1(k2 * B * B) / (2 * k2) + k3 * B * B / 2  # noqa: E731
    u_hi = mp.log((NU_VAC - k3) / k1) / k2
    uc = root(lambda u: dHf(mp.sqrt(u)) - NU_VAC, mp.mpf(0), u_hi)
    Bc = mp.sqrt(uc)
    law = BDriven(Hf, dHf, energy, B_cut=Bc)
    return law, {"mu_r_initial": 1 / (MP_MU0 * (k1 + k3)), "B_cut": Bc, "J_saturation_T": Bc - MP_MU0 * Hf(Bc)}


def marrocco_law(bh):
    al, tau, c, e = (mp.mpf(bh[k]) for k in ("alpha", "tau", "c", "epsilon"))

    def y(B):
        x = (B * B) ** al
        return x / (x + tau)
    Hf = lambda B: B * NU_VAC * (e + (c - e) * y(B))  # noqa: E731
    dHf = lambda B: NU_VAC * (e + (c - e) * (y(B) + 2 * al * y(B) * (1 - y(B))))  # noqa: E731
    # the cut: the first B where dH/dB = 1/mu0, by root finding on the derivative in B (not the quadratic in y)
    B_knee = tau ** (1 / (2 * al))
    grid = [B_knee * mp.mpf(10) ** (mp.mpf(k) / 200 - 3) for k in range(0, 1201)]
    prev = mp.mpf(0)
    for b in grid:
        if dHf(b) > NU_VAC:
            break
        prev = b
    Bc = root(lambda b: dHf(b) - NU_VAC, prev, b)
    law = BDriven(Hf, dHf, None, B_cut=Bc)
    return law, {"mu_r_initial": 1 / e, "B_cut": Bc, "J_saturation_T": Bc - MP_MU0 * Hf(Bc)}


def smooth_knee_law(bh):
    mur, Bs = mp.mpf(bh["mu_r"]), mp.mpf(bh["B_sat_T"])
    d = mp.mpf(bh.get("knee_width_T", 0.05 * bh["B_sat_T"]))
    nui = 1 / (MP_MU0 * mur)
    B1, B2 = Bs - d, Bs + d

    def Hf(B):
        if B <= B1:
            return nui * B
        if B <= B2:
            return nui * B + (NU_VAC - nui) * (B - B1) ** 2 / (4 * d)
        return nui * Bs + NU_VAC * (B - Bs)

    def dHf(B):
        if B <= B1:
            return nui
        if B <= B2:
            return nui + (NU_VAC - nui) * (B - B1) / (2 * d)
        return NU_VAC

    def energy(B):
        return mp.quad(Hf, [mp.mpf(0)] + [x for x in (B1, B2) if x < B] + [B])
    law = BDriven(Hf, dHf, energy)
    return law, {"mu_r_initial": mur, "J_saturation_T": Bs * (1 - 1 / mur), "B_joints": [B1, B2]}


def knee_law(bh):
    mur, Bs = mp.mpf(bh["mu_r"]), mp.mpf(bh["B_sat_T"])
    nui = 1 / (MP_MU0 * mur)

    def Hf(B):
        return nui * B if B <= Bs else nui * Bs + NU_VAC * (B - Bs)

    def dHf(B):
        return nui if B <= Bs else NU_VAC

    def energy(B):
        return mp.quad(Hf, [mp.mpf(0), B] if B <= Bs else [mp.mpf(0), Bs, B])
    return BDriven(Hf, dHf, energy), {"mu_r_initial": mur, "J_saturation_T": Bs * (1 - 1 / mur)}


# ------------------------------------------------------------------------------------------------ expressions
# each: (the expression text the case gives, the same formula as an mpmath function of x, its derivative)
EXPRESSIONS = {
    "nu_brauer": ("k1*exp(k2*B_mag^2) + k3",
                  lambda x, p: p["k1"] * mp.exp(p["k2"] * x * x) + p["k3"]),
    "H_poly": ("a1*B_mag + a3*B_mag^3 + a9*B_mag^9",
               lambda x, p: p["a1"] * x + p["a3"] * x ** 3 + p["a9"] * x ** 9),
    "M_fk": ("Ms*H_mag/(a + H_mag)", lambda x, p: p["Ms"] * x / (p["a"] + x)),
    "B_sin": ("mu0*(H_mag + Ms*sin(H_mag/h0))", lambda x, p: MP_MU0 * (x + p["Ms"] * mp.sin(x / p["h0"]))),
}


def expression_law(bh, which):
    _, fn = EXPRESSIONS[which]
    p = {k: mp.mpf(v) for k, v in bh.get("parameters", {}).items()}
    field = bh["of"][0]
    xe = mp.mpf(bh["range"][field][1])
    gives = bh["gives"]
    fx = lambda x: fn(x, p)  # noqa: E731
    dfx = lambda x: mp.diff(fx, x)  # noqa: E731
    if field == "B_mag":
        if gives == "H_A_m":
            Hf, dHf = (lambda B: fx(B) - fx(mp.mpf(0))), dfx
        else:  # nu_m_H
            Hf, dHf = (lambda B: B * fx(B)), (lambda B: fx(B) + B * dfx(B))
        # the cut: first B in [0, x_e] with dH/dB > 1/mu0 (root by bracketing on a fine grid; the cases have one)
        grid = [xe * mp.mpf(k) / 4000 for k in range(4001)]
        Bc, prev = None, mp.mpf(0)
        for b in grid[1:]:
            if dHf(b) > NU_VAC:
                Bc = root(lambda t: dHf(t) - NU_VAC, prev, b)
                break
            prev = b
        law = BDriven(Hf, dHf, None, B_cut=Bc, B_e=None if Bc is not None else xe)
        info = {"mu_r_initial": 1 / (MP_MU0 * dHf(mp.mpf(0))), "B_cut": Bc, "B_max_T": xe}
        if Bc is not None:
            info["J_saturation_T"] = Bc - MP_MU0 * Hf(Bc)
            info["cut_at"] = Bc
        else:
            LB = xe / 10
            info["B_blend_end_T"] = xe + LB
            info["J_saturation_T"] = J_continued(xe, Hf(xe), dHf(xe), LB)
        return law, info
    # H-driven
    if gives == "B_T":
        Bf = lambda H: fx(H) - fx(mp.mpf(0))  # noqa: E731
        dBf = dfx
    else:  # M_A_m
        Bf = lambda H: MP_MU0 * (H + fx(H) - fx(mp.mpf(0)))  # noqa: E731
        dBf = lambda H: MP_MU0 * (1 + dfx(H))  # noqa: E731
    grid = [xe * mp.mpf(k) / 4000 for k in range(4001)]
    Hc, prev = None, mp.mpf(0)
    for h in grid[1:]:
        if dBf(h) < MP_MU0:
            Hc = root(lambda t: dBf(t) - MP_MU0, prev, h)
            break
        prev = h
    H_top = Hc if Hc is not None else xe

    def co(H):
        return mp.quad(Bf, [mp.mpf(0)] + [H * mp.mpf(k) / 8 for k in range(1, 9)])
    B_top = Bf(H_top)
    w_top = H_top * B_top - co(H_top)
    if Hc is not None:
        Mc = B_top / MP_MU0 - Hc

        def beyond(B):
            return B / MP_MU0 - Mc, NU_VAC, w_top + Hc * (B - B_top) + NU_VAC * (B - B_top) ** 2 / 2
        # the declared range ends at H = x_e; beyond the cut the law's magnetization is Mc, so its B there is mu0 (x_e + Mc)
        info = {"B_cut": B_top, "cut_at": Hc, "J_saturation_T": B_top - MP_MU0 * Hc, "B_max_T": MP_MU0 * (xe + Mc)}
    else:
        ge = 1 / dBf(H_top)
        LB = B_top / 10

        def beyond(B):
            return blend(B_top, H_top, ge, w_top, LB, B)
        info = {"B_cut": None, "B_max_T": B_top, "B_blend_end_T": B_top + LB,
                "J_saturation_T": J_continued(B_top, H_top, ge, LB)}
    law = HDriven(Bf, dBf, co, H_top=H_top, beyond={"B0": B_top, "at": beyond})
    info["mu_r_initial"] = dBf(mp.mpf(0)) / MP_MU0
    return law, info


# ------------------------------------------------------------------------------------------------ composite laws
def single_law(bh):
    kind = bh["law"]
    if kind in ("langevin", "brillouin", "tanh", "froehlich_kennelly", "arctan"):
        return family_law(kind, bh)
    return {"brauer": brauer_law, "marrocco": marrocco_law, "smooth_knee": smooth_knee_law, "knee": knee_law}[kind](bh)


class Mixture:
    """M interpolated linearly in T at fixed H between two H-driven family members."""

    def __init__(self, a: HDriven, b: HDriven, theta):
        self.a, self.b, self.t = a, b, mp.mpf(theta)

    def B_of_H(self, H):
        return (1 - self.t) * self.a.Bf(H) + self.t * self.b.Bf(H)

    def at(self, B):
        B = mp.mpf(B)
        if B == 0:
            H = mp.mpf(0)
        else:
            H = root(lambda h: self.B_of_H(h) - B, mp.mpf(0), B / MP_MU0)
        g = 1 / ((1 - self.t) * self.a.dBf(H) + self.t * self.b.dBf(H))
        w = H * B - ((1 - self.t) * self.a.co(H) + self.t * self.b.co(H))
        return H, g, w


def effective_value(base_law, method: str, sinus: str, X0):
    """The effective curve at amplitude X0 (H0 for sinusoidal H: returns B_eff; B0 for sinusoidal B: returns H_eff),
    by tanh-sinh quadrature over the phase, on a base H-driven law with closed-form B(H) and co-energy."""
    X0 = mp.mpf(X0)
    if X0 == 0:
        return mp.mpf(0)
    half = [mp.mpf(0), mp.pi / 4, mp.pi / 2]
    if sinus == "H":
        Bf, co = base_law.Bf, base_law.co
        if method == "simple_energy":
            return 2 * co(X0) / X0
        if method == "average_energy":
            return 8 / (mp.pi * X0) * mp.quad(lambda ph: co(X0 * mp.sin(ph)), half)
        return 4 / mp.pi * mp.quad(lambda ph: Bf(X0 * mp.sin(ph)) * mp.sin(ph), half)
    Hw = lambda b: base_law.at(b)[0]  # noqa: E731
    ww = lambda b: base_law.at(b)[2]  # noqa: E731
    if method == "simple_energy":
        return 2 * ww(X0) / X0
    if method == "average_energy":
        return 8 / (mp.pi * X0) * mp.quad(lambda ph: ww(X0 * mp.sin(ph)), half)
    return 4 / mp.pi * mp.quad(lambda ph: Hw(X0 * mp.sin(ph)) * mp.sin(ph), half)


# ------------------------------------------------------------------------------------------------ the cases
def B_points(B_ref, beyond: float = 3.0, n_log: int = 14, n_lin: int = 26):
    """Flux densities at which a case is compared: log-spaced from 1e-6 to 0.3 B_ref, then linearly to `beyond` B_ref."""
    B_ref = mp.mpf(B_ref)
    pts = [B_ref * mp.mpf(10) ** (-6 + mp.mpf(k) * mp.mpf("5.477") / (n_log - 1)) for k in range(n_log)]
    pts += [B_ref * (mp.mpf("0.31") + (beyond - mp.mpf("0.31")) * mp.mpf(k) / (n_lin - 1)) for k in range(n_lin)]
    return pts


def points_of(law, Bs, H_driven: bool, dM=None):
    """The law at each B, with cond = d ln H / d ln B and, for a family (dM given), sg = |d ln g / d ln H| =
    |H M''(H) / (1 + M'(H))|: the relative error of dH/dB is at most sg times that of H, plus rounding."""
    out = []
    for B in Bs:
        H, g, w = law.at(B)
        cond = (B / H) * g if H != 0 else mp.mpf(1)
        pt = {"B": f(B), "H": f(H), "dHdB": f(g), "w": f(w), "cond": f(cond)}
        if dM is not None:
            pt["sg"] = f(abs(H * mp.diff(dM, H) / (1 + dM(H)))) if H != 0 else 0.0
        out.append(pt)
    return out


def case(name, bh, law, info, Bs, findings, kind_class, extra=None, dM=None):
    c = {"name": name, "bh": bh, "kind_class": kind_class, "findings": findings,
         "mu_r_initial": f(info["mu_r_initial"]), "J_saturation_T": f(info["J_saturation_T"]),
         "B_cut_T": f(info["B_cut"]) if info.get("B_cut") is not None else None,
         "B_max_T": f(info["B_max_T"]) if info.get("B_max_T") is not None else None,
         "B_blend_end_T": f(info["B_blend_end_T"]) if info.get("B_blend_end_T") is not None else None,
         "points": points_of(law, Bs, kind_class == "h_driven", dM)}
    if info.get("cut_at") is not None:
        c["cut_at"] = f(info["cut_at"])
    for k in ("Ms_A_m", "a_A_m"):
        if k in info:
            c[k] = f(info[k])
    if extra:
        c.update(extra)
    return c


FAMILY_CASES = [
    ("langevin_ms_a", {"law": "langevin", "Ms_A_m": 1.27e6, "a_A_m": 100.0}),
    ("langevin_js_mur", {"law": "langevin", "Js_T": 1.6, "mu_r_initial": 5000.0, "curve": "anhysteretic"}),
    ("brillouin_j15", {"law": "brillouin", "Ms_A_m": 1.2e6, "a_A_m": 400.0, "J": 1.5}),
    ("brillouin_j05", {"law": "brillouin", "Ms_A_m": 1.2e6, "a_A_m": 400.0, "J": 0.5}),
    ("tanh_js_mur", {"law": "tanh", "Js_T": 1.8, "mu_r_initial": 5000.0}),
    ("froehlich_js_mur", {"law": "froehlich_kennelly", "Js_T": 2.0, "mu_r_initial": 1e4}),
    ("froehlich_mu_r_1e6", {"law": "froehlich_kennelly", "Js_T": 0.8, "mu_r_initial": 1e6}),
    ("arctan_ms_a", {"law": "arctan", "Ms_A_m": 1.4e6, "a_A_m": 200.0}),
    # small J at mu_r 1e6: q x >= 1 over most of the range, where p^2 L'(p x) - q^2 L'(q x) cancels completely
    ("brillouin_j005_mu_r_1e6", {"law": "brillouin", "Js_T": 1.2, "mu_r_initial": 1e6, "J": 0.05}),
]
B_DRIVEN_CASES = [
    ("brauer", {"law": "brauer", "k1_m_H": 30.0, "k2_1_T2": 2.0, "k3_m_H": 120.0}, ["law.continued"]),
    ("marrocco", {"law": "marrocco", "alpha": 6.0, "tau": 1000.0, "c": 1.0, "epsilon": 2e-4}, ["law.continued"]),
    ("smooth_knee", {"law": "smooth_knee", "mu_r": 1000.0, "B_sat_T": 1.6, "knee_width_T": 0.1}, []),
    ("smooth_knee_default_width", {"law": "smooth_knee", "mu_r": 3000.0, "B_sat_T": 1.2}, []),
    ("knee_object", {"law": "knee", "mu_r": 1000.0, "B_sat_T": 1.6, "allow_c0": True}, ["law.not_smooth"]),
]
EXPRESSION_CASES = [
    ("expr_nu_brauer", "nu_brauer", {"law": "expression", "of": ["B_mag"], "gives": "nu_m_H",
                                     "expr": EXPRESSIONS["nu_brauer"][0], "parameters": {"k1": 30.0, "k2": 2.0, "k3": 120.0},
                                     "range": {"B_mag": [0, 2.2]}}, ["law.continued"]),
    ("expr_H_poly", "H_poly", {"law": "expression", "of": ["B_mag"], "gives": "H_A_m", "expr": EXPRESSIONS["H_poly"][0],
                               "parameters": {"a1": 200.0, "a3": 50.0, "a9": 30.0}, "range": {"B_mag": [0, 1.8]}}, []),
    ("expr_M_fk", "M_fk", {"law": "expression", "of": ["H_mag"], "gives": "M_A_m", "expr": EXPRESSIONS["M_fk"][0],
                           "parameters": {"Ms": 1.5e6, "a": 150.0}, "range": {"H_mag": [0, 1e6]}}, []),
    ("expr_B_sin_cut", "B_sin", {"law": "expression", "of": ["H_mag"], "gives": "B_T", "expr": EXPRESSIONS["B_sin"][0],
                                 "parameters": {"Ms": 1e6, "h0": 1000.0}, "range": {"H_mag": [0, 3000.0]}},
     ["law.continued"]),
]
TEMPERATURE_MEMBERS = [
    {"law": "froehlich_kennelly", "T_K": 4.2, "Js_T": 2.1, "mu_r_initial": 2e4},
    {"law": "langevin", "T_K": 77.0, "Js_T": 2.0, "mu_r_initial": 8000.0},
    {"law": "tanh", "T_K": 293.0, "Js_T": 1.8, "mu_r_initial": 3000.0},
]
EFFECTIVE_BASE = {"law": "tanh", "Js_T": 1.8, "mu_r_initial": 5000.0}
EFFECTIVE_BASE_SHARP = {"law": "froehlich_kennelly", "Js_T": 0.8, "mu_r_initial": 1e6}


def build_cases(effective_points: int = 16) -> list[dict]:
    cases = []
    for name, bh in FAMILY_CASES:
        law, info = family_law(bh["law"], bh)
        cases.append(case(name, bh, law, info, B_points(info["J_saturation_T"]), [], "h_driven", dM=info["dM"]))
    for name, bh, fnd in B_DRIVEN_CASES:
        law, info = single_law(bh)
        ref = info.get("B_cut") or mp.mpf(bh.get("B_sat_T", 1.6))
        extra = {"B_joints_T": [f(x) for x in info.get("B_joints", [])]}
        cases.append(case(name, bh, law, info, B_points(ref), fnd, "b_driven", extra))
    for name, which, bh, fnd in EXPRESSION_CASES:
        law, info = expression_law(bh, which)
        cls = "h_driven" if bh["of"] == ["H_mag"] else "b_driven"
        cases.append(case(name, bh, law, info, B_points(info["B_max_T"], beyond=2.5), fnd, cls))
    # temperature: between the Langevin (77 K) and the tanh (293 K) members
    at_T = 200.0
    theta = (mp.mpf(at_T) - 77) / (293 - 77)
    la, ia = family_law("langevin", TEMPERATURE_MEMBERS[1])
    lb, ib = family_law("tanh", TEMPERATURE_MEMBERS[2])
    mix = Mixture(la, lb, theta)
    info = {"mu_r_initial": (1 - theta) * ia["mu_r_initial"] + theta * ib["mu_r_initial"],
            "J_saturation_T": (1 - theta) * ia["J_saturation_T"] + theta * ib["J_saturation_T"]}
    bh = {"law": "temperature", "at_T_K": at_T, "curves": TEMPERATURE_MEMBERS}
    cases.append(case("temperature_mixed_kinds", bh, mix, info, B_points(info["J_saturation_T"]), [], "h_driven",
                      {"theta": f(theta)}))
    # temperature with Ms linear in T: the mixture is the Langevin law of the interpolated Ms exactly
    lin = [{"law": "langevin", "T_K": 4.0, "Ms_A_m": 1.6e6, "a_A_m": 100.0},
           {"law": "langevin", "T_K": 300.0, "Ms_A_m": 1.2e6, "a_A_m": 100.0}]
    at_T = 150.0
    theta = (mp.mpf(at_T) - 4) / (300 - 4)
    Ms_mid = (1 - theta) * mp.mpf("1.6e6") + theta * mp.mpf("1.2e6")
    law, info = family_law("langevin", {"law": "langevin", "Ms_A_m": Ms_mid, "a_A_m": 100.0})
    cases.append(case("temperature_linear_Ms", {"law": "temperature", "at_T_K": at_T, "curves": lin}, law, info,
                      B_points(info["J_saturation_T"]), [], "h_driven", {"theta": f(theta), "Ms_mid_A_m": f(Ms_mid)}))
    # effective curves of a tanh law (all six), and two of a Froehlich-Kennelly law with mu_r 1e6 (a knee 200 times
    # sharper): points (amplitude, effective value) of the curve
    combos = [(EFFECTIVE_BASE, "", "2.5", m, si) for m in ("simple_energy", "average_energy", "first_harmonic")
              for si in ("H", "B")]
    combos += [(EFFECTIVE_BASE_SHARP, "_mu_r_1e6", "1.0", "first_harmonic", "H"),
               (EFFECTIVE_BASE_SHARP, "_mu_r_1e6", "1.0", "average_energy", "B")]
    for base_bh, tag, b_txt, method, sinus in combos:
        base, binfo = family_law(base_bh["law"], base_bh)
        b_end = mp.mpf(b_txt)
        bh = {"law": "effective", "method": method, "sinusoidal": sinus, "of_law": base_bh,
              "range": {"B_mag": [0, float(b_txt)]}}
        mp.mp.dps = 30
        pts = []
        if sinus == "B":
            amps = [b_end * mp.mpf(10) ** (-5 + mp.mpf(5) * k / (effective_points - 1)) for k in range(effective_points)]
            for B0 in amps:
                pts.append({"B": f(B0), "H": f(effective_value(base, method, "B", B0))})
            H_end = None
        else:
            H_end = root(lambda h: effective_value(base, method, "H", h) - b_end, mp.mpf("1e-3"), b_end / MP_MU0)
            amps = [H_end * mp.mpf(10) ** (-6 + mp.mpf(6) * k / (effective_points - 1)) for k in range(effective_points)]
            for H0 in amps:
                pts.append({"B": f(effective_value(base, method, "H", H0)), "H": f(H0)})
        mp.mp.dps = 50
        cases.append({"name": f"effective_{method}_{sinus}{tag}", "bh": bh, "kind_class": "resampled",
                      "findings": [], "mu_r_initial": f(binfo["mu_r_initial"]), "B_max_T": float(b_txt),
                      "H_end_A_m": f(H_end) if H_end is not None else None, "B_cut_T": None,
                      "B_blend_end_T": f(b_end * mp.mpf("1.1")), "points": pts})
    return cases


def reference() -> dict:
    return {"generator": "tests/reference/bh_law_families_reference.py", "mu0": MU0, "digits": 50,
            "cases": build_cases()}


OUT = Path(__file__).resolve().parents[2] / "cpp" / "tests" / "data" / "bh_law_families_reference.json"


def main(argv: list[str]) -> int:
    data = reference()
    text = json.dumps(data, indent=1, sort_keys=True) + "\n"
    if "--write" in argv:
        OUT.write_text(text)
        print(f"wrote {OUT} ({len(data['cases'])} cases)")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
