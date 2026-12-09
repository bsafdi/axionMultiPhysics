"""Closed forms for the full-wave (RF) permeability of a magnetic material at a static bias. Pure Python (numpy, scipy);
no engine code is imported. Used by tests/test_fullwave_permeability_axi.py and tests/test_fullwave_permeability_3d.py,
checked by tests/test_fullwave_permeability_reference.py.

Time convention e^{-i omega t}, as the engines: a passive material has Im mu >= 0, and an impedance is Z = R - i omega L.

* The bias tensor of reversible data (one complex relative permeability along the static field, one across it):
  mu = mu0 [mu_t (I - b b^T) + mu_p b b^T], b the unit static field; its inverse has the same form with 1/mu_t and
  1/mu_p. It is complex symmetric (reciprocal); its anti-Hermitian part has the eigenvalues Im mu_p and Im mu_t (twice),
  so it is passive exactly when both tables are, which is what the parser checks.
* Power dissipated by a time-harmonic field (amplitude phasors): P = (omega / 2) int H^* . Im(mu) H dV.
* A shorted TEM stub of a coaxial line filled with (mu_r, eps_r): Z = -i Z_c tan(k l), Z_c = (eta0 / 2 pi) ln(b/a)
  sqrt(mu_r / eps_r), k = k0 sqrt(mu_r eps_r) (Pozar, Microwave Engineering, 4th ed., ch. 2, with j -> -i). The sealed
  two-stub cavity of tests/test_fullwave.py (the readout port between the stubs, each stub seen through half the
  vacuum port gap) and the wall loss integral Gamma = oint |H|^2 dA / I^2 from the line currents.
* A sphere (radius a, relative permeability mu_r, conductivity sigma) in a uniform time-harmonic field (quasi-static
  outside): magnetic polarizability alpha = 4 pi a^3 (2 mu_r J - J') / (2 (mu_r J + J')), J = j1(x), J' = d(x j1)/dx at
  x = k a, k^2 = i omega mu0 mu_r sigma; m = alpha H0. Limits: (mu_r - 1)/(mu_r + 2) without conductivity; the
  conducting non-magnetic sphere of tests/test_fullwave.py for mu_r = 1. Derived in the docstring of
  `sphere_polarizability`. For a uniaxial sphere whose axis is along the applied field, the interior field is
  uniform and only mu_p enters.
* A toroidal core (rectangular section, radii r1-r2, height h) in a toroidal field, read out along that field
  (quasi-static): dZ = -i omega mu0 (h / 2 pi) int_{r1}^{r2} (mu_r(r) - 1) dr / r.
* A ring of wire radius rho_w in a coaxial sleeve (rho_w < rho < rho_i) of relative permeability mu_r, read out by the
  ring (straight-wire limit, quasi-static): dZ = -i omega mu0 (mu_r - 1) R ln(rho_i / rho_w).
* A Debye relaxation mu_r(f) = mu_inf + (mu_s - mu_inf) / (1 - i f / f_r): a passive, causal dispersion for test data.
"""
from __future__ import annotations

import cmath
import math

import numpy as np
from scipy import integrate

MU0 = 1.25663706212e-6        # H/m, as units::mu0
C0 = 299792458.0
EPS0 = 1.0 / (MU0 * C0 * C0)
ETA0 = MU0 * C0


# ------------------------------------------------------------------------------------------------ the bias tensor
def tensor_mu_r(b, mu_p: complex, mu_t: complex) -> np.ndarray:
    """Relative permeability tensor at a static field along b (normalised here): mu_t (I - b b^T) + mu_p b b^T."""
    b = np.asarray(b, float)
    b = b / np.linalg.norm(b)
    P = np.outer(b, b)
    return mu_t * (np.eye(len(b)) - P) + mu_p * P


def tensor_nu_r(b, mu_p: complex, mu_t: complex) -> np.ndarray:
    """Its inverse, the relative reluctivity tensor: (1/mu_t)(I - b b^T) + (1/mu_p) b b^T."""
    return tensor_mu_r(b, 1.0 / mu_p, 1.0 / mu_t)


def dissipated_power(H, mu_r_tensor, omega: float) -> float:
    """(omega / 2) H^* . Im(mu) H per unit volume, Im(mu) = mu0 (mu - mu^H) / 2i for a general tensor."""
    H = np.asarray(H, complex)
    M = MU0 * np.asarray(mu_r_tensor, complex)
    anti = (M - M.conj().T) / 2j
    return float((omega / 2) * np.real(H.conj() @ anti @ H))


def passive(mu_p: complex, mu_t: complex) -> bool:
    """The tensor is passive (its anti-Hermitian part positive semidefinite) exactly when both values are."""
    return mu_p.imag >= 0 and mu_t.imag >= 0


# ---------------------------------------------------------------------------------------------------- dispersion
def debye(f, mu_s: complex, mu_inf: complex, f_r: float):
    """Debye relaxation in e^{-i omega t}: mu_inf + (mu_s - mu_inf) / (1 - i f / f_r); Im >= 0 for mu_s > mu_inf."""
    f = np.asarray(f, float)
    return mu_inf + (mu_s - mu_inf) / (1.0 - 1j * f / f_r)


def pchip_log_f(rows, values, f):
    """The interpolant of reversible data in the frequency: PCHIP (scipy's PchipInterpolator, Fritsch-Carlson with the
    Fritsch-Butland slopes) in ln f, of the real and of the imaginary part separately; values at the rows `rows`."""
    from scipy.interpolate import PchipInterpolator
    t = np.log(np.asarray(rows, float))
    v = np.asarray(values, complex)
    tf = np.log(np.asarray(f, float))
    return PchipInterpolator(t, v.real)(tf) + 1j * PchipInterpolator(t, v.imag)(tf)


def table(f_Hz, B_T, values) -> dict:
    """A reversible-data table of the design format: rows f, columns B; values[i][j] complex."""
    v = np.asarray(values, complex).reshape(len(f_Hz), len(B_T))
    return {"f_Hz": [float(x) for x in f_Hz], "B_T": [float(x) for x in B_T],
            "re": [[float(x.real) for x in row] for row in v], "im": [[float(x.imag) for x in row] for row in v]}


def table_value(tab: dict, f: float, B: float) -> complex:
    """The table at a tabulated frequency, linear in B between columns (the tests use data linear in B, which every
    interpolation that reproduces linear functions returns exactly, and frequencies on the rows)."""
    fs = np.asarray(tab["f_Hz"])
    i = int(np.argmin(abs(fs - f)))
    assert abs(fs[i] / f - 1) < 1e-12, "the tests evaluate the data on its frequency rows"
    re = np.interp(B, tab["B_T"], tab["re"][i])
    im = np.interp(B, tab["B_T"], tab["im"][i])
    return complex(re, im)


# ---------------------------------------------------------------------------------------------------- coax stubs
def coax_Zc(a: float, b: float, mu_r: complex = 1.0, eps_r: complex = 1.0) -> complex:
    return ETA0 / (2 * math.pi) * math.log(b / a) * cmath.sqrt(mu_r / eps_r)


def _section(V: complex, I: complex, Zc: complex, k: complex, d: float):
    """(V, I) moved by d along a line away from its short (Z = V/I = -i Zc tan(k s) from the short)."""
    c, s = cmath.cos(k * d), cmath.sin(k * d)
    return V * c - 1j * Zc * I * s, I * c - 1j * (V / Zc) * s


def two_stub_port(f: float, a: float, b: float, g: float, l1: float, l2: float, mu_r: complex = 1.0,
                  eps_r: complex = 1.0) -> dict:
    """The sealed coax of tests/test_fullwave.py: stubs of length l1 and l2 filled with (mu_r, eps_r), shorted at
    their far ends, each joined to the port through half the vacuum port gap g, in parallel at the port (unit port
    current). Returns Z and the wall loss integral Gamma = oint |H|^2 dA over the inner (radius a) and outer
    (radius b) walls and the two shorting caps, with H_phi = I(s) / (2 pi r) of the line currents."""
    k0 = 2 * math.pi * f / C0
    k = k0 * cmath.sqrt(mu_r * eps_r)
    Zf, Zv = coax_Zc(a, b, mu_r, eps_r), coax_Zc(a, b)
    out = {}
    stubs = []
    for l in (l1, l2):
        V, I = _section(0.0, 1.0, Zf, k, l)          # unit current at the short
        Vp, Ip = _section(V, I, Zv, k0, g / 2)      # at the port
        stubs.append((l, Vp / Ip, Ip))
    Z1, Z2 = stubs[0][1], stubs[1][1]
    Z = Z1 * Z2 / (Z1 + Z2)
    V = Z * 1.0
    gamma = 0.0
    wall = (1 / (2 * math.pi)) * (1 / a + 1 / b)   # oint |H|^2 dA per unit length per |I|^2 on both walls
    for (l, Zi, Ip_unit) in stubs:
        Is = (V / Zi) / Ip_unit                     # current at this stub's short
        # filled section: I(s) = Is cos(k s); vacuum half gap: continued from its far end
        f_int = integrate.quad(lambda s: abs(Is * cmath.cos(k * s)) ** 2, 0, l, epsabs=0, epsrel=1e-12, limit=200)[0]
        Vb, Ib = _section(0.0, Is, Zf, k, l)
        g_int = integrate.quad(lambda s: abs(_section(Vb, Ib, Zv, k0, s)[1]) ** 2, 0, g / 2, epsabs=0,
                               epsrel=1e-12)[0]
        gamma += wall * (f_int + g_int) + abs(Is) ** 2 * math.log(b / a) / (2 * math.pi)
    out.update(Z=Z, Gamma=gamma, Z1=Z1, Z2=Z2)
    return out


def shorted_stub_resonance(l_eff: float, mu_r: complex, eps_r: complex = 1.0) -> dict:
    """Quarter-wave (open-circuit) resonance of a shorted stub of length l_eff filled with (mu_r, eps_r): the complex
    frequency where tan(k l) is infinite, k l = pi/2: f = c / (4 l sqrt(mu_r eps_r)) (complex); Q = Re f / (2 |Im f|).
    For a frequency-independent mu_r = mu'(1 + i tan_m) in vacuum, Q -> 1 / tan_m to first order."""
    fc = C0 / (4 * l_eff * cmath.sqrt(mu_r * eps_r))
    return {"f_complex": fc, "f_Hz": fc.real, "Q": fc.real / (2 * abs(fc.imag))}


# ------------------------------------------------------------------------------------------------------- spheres
def _j1(x: complex) -> complex:
    if abs(x) < 1e-3:
        return x / 3 - x ** 3 / 30 + x ** 5 / 840
    return cmath.sin(x) / x ** 2 - cmath.cos(x) / x


def _dxj1(x: complex) -> complex:
    """d(x j1(x))/dx."""
    if abs(x) < 1e-3:
        return 2 * x / 3 - 4 * x ** 3 / 30 + 6 * x ** 5 / 840
    return cmath.cos(x) / x - cmath.sin(x) / x ** 2 + cmath.sin(x)


def sphere_polarizability(a: float, mu_r: complex, sigma: float = 0.0, f: float = 0.0) -> complex:
    """Magnetic polarizability alpha [m^3] (m = alpha H0) of a sphere in a uniform field H0 e^{-i omega t}, the
    displacement current neglected (quasi-static outside, eddy currents inside).

    Inside, A_phi = C j1(k r) sin(theta) with k^2 = i omega mu0 mu_r sigma; outside, A_phi = (B0 r / 2 + D / r^2)
    sin(theta). Continuity of B_r (of A_phi) and of H_theta = (1/(mu r)) d(r A_phi)/dr at r = a gives
    D / a^3 = B0 (2 mu_r J - J') / (2 (mu_r J + J')), J = j1(ka), J' = d(x j1)/dx at x = ka; the dipole moment is
    m = 4 pi D / mu0, so alpha = 4 pi a^3 D / (a^3 B0)."""
    if sigma == 0.0 or f == 0.0:
        return 4 * math.pi * a ** 3 * (mu_r - 1) / (mu_r + 2)
    k = cmath.sqrt(1j * 2 * math.pi * f * MU0 * mu_r * sigma)
    x = k * a
    if abs(x) < 1e-3:
        J, Jp = _j1(x), _dxj1(x)
    else:  # J and J' divided by sin(x), through cot(x), which stays finite in the skin limit (|Im x| large)
        E = cmath.exp(2j * x) if x.imag >= 0 else cmath.exp(-2j * x)
        c = 1j * (E + 1) / (E - 1) if x.imag >= 0 else 1j * (1 + E) / (1 - E)
        J, Jp = 1 / x ** 2 - c / x, c / x - 1 / x ** 2 + 1
    return 4 * math.pi * a ** 3 * (2 * mu_r * J - Jp) / (2 * (mu_r * J + Jp))


def loop_impedance_change(f: float, alpha: complex, h0: float) -> complex:
    """dZ = -i omega mu0 alpha h0^2 of a small polarizable body at a point where the loop's field per ampere is h0."""
    return -1j * 2 * math.pi * f * MU0 * alpha * h0 ** 2


# ------------------------------------------------------------------------------------------- cores and sleeves
def ring_core_dZ(f: float, h: float, r1: float, r2: float, mu_r_of_r) -> complex:
    """Quasi-static dZ of a toroidal core in a toroidal readout field: -i omega mu0 (h/2pi) int (mu_r(r) - 1) dr/r."""
    re = integrate.quad(lambda r: (complex(mu_r_of_r(r)) - 1).real / r, r1, r2, epsabs=0, epsrel=1e-13, limit=200)[0]
    im = integrate.quad(lambda r: (complex(mu_r_of_r(r)) - 1).imag / r, r1, r2, epsabs=0, epsrel=1e-13, limit=200)[0]
    return -1j * 2 * math.pi * f * MU0 * h / (2 * math.pi) * complex(re, im)


def sleeve_dZ(f: float, R: float, rho_w: float, rho_i: float, mu_r: complex) -> complex:
    """Straight-wire limit of a ring (major radius R) in a coaxial sleeve of constant mu_r: -i omega mu0 (mu_r - 1)
    R ln(rho_i / rho_w); its model error is of order rho_i / R."""
    return -1j * 2 * math.pi * f * MU0 * (mu_r - 1) * R * math.log(rho_i / rho_w)


# ------------------------------------------------------------------------------------------------- self checks
def self_checks() -> dict:
    """Numbers the self-test asserts (tests/test_fullwave_permeability_reference.py)."""
    out = {}
    # tensor: inverse, symmetric, eigenvalues along and across
    b = np.array([0.3, -0.5, 0.8])
    mp, mt = 4.0 + 2.0j, 30.0 + 5.0j
    M, N = tensor_mu_r(b, mp, mt), tensor_nu_r(b, mp, mt)
    out["tensor_inverse"] = float(abs(M @ N - np.eye(3)).max())
    out["tensor_symmetry"] = float(abs(M - M.T).max())
    bn = b / np.linalg.norm(b)
    out["tensor_along"] = abs(bn @ M @ bn - mp)
    t = np.cross(bn, [1.0, 0.0, 0.0])
    t /= np.linalg.norm(t)
    out["tensor_across"] = abs(t @ M @ t - mt)
    # dissipation along and across: (omega/2) mu0 Im(mu) |H|^2
    w = 2 * math.pi * 1e6
    out["dissipation_along"] = abs(dissipated_power(bn, M, w) / (w / 2 * MU0 * mp.imag) - 1)
    out["dissipation_across"] = abs(dissipated_power(t, M, w) / (w / 2 * MU0 * mt.imag) - 1)
    # Debye: passive, the static and high-frequency limits
    d = debye([0.0, 1e12], 50.0, 2.0, 1e5)
    out["debye_limits"] = float(max(abs(d[0] - 50.0), abs(d[1] - 2.0) / 1e-4))
    out["debye_passive"] = bool(np.all(debye(np.logspace(2, 9, 50), 50.0, 2.0, 1e5).imag >= 0))
    # sphere: the static limit, mu_r = 1 against the conducting sphere of tests/test_fullwave.py, small x
    out["sphere_static"] = abs(sphere_polarizability(0.05, 5 + 2j, 1.0, 1e-9) / sphere_polarizability(0.05, 5 + 2j) - 1)
    s, sig, f = 0.05, 1e6, 3e3
    delta = math.sqrt(2 / (2 * math.pi * f * MU0 * sig))
    x = (1 + 1j) / delta * s
    alpha_cond = -2 * math.pi * s ** 3 * (1 - 3 / x ** 2 + 3 / (x * cmath.tan(x)))
    out["sphere_conducting"] = abs(sphere_polarizability(s, 1.0, sig, f) / alpha_cond - 1)
    # a passive sphere dissipates: Re dZ = omega mu0 h0^2 Im alpha > 0
    out["sphere_passive"] = sphere_polarizability(0.05, 5 + 2j, 1e6, 1e3).imag > 0
    # coax: vacuum against test_fullwave's closed form; the stub resonance
    a, bb, g, l1, l2 = 0.05, 0.15, 0.005, 0.6, 0.3
    fq = 150e6
    kk = 2 * math.pi * fq / C0
    L1, L2 = l1 + g / 2, l2 + g / 2
    Z0 = coax_Zc(a, bb)
    t1, t2 = math.tan(kk * L1), math.tan(kk * L2)
    Zref = -1j * Z0 * t1 * t2 / (t1 + t2)
    out["coax_vacuum"] = abs(two_stub_port(fq, a, bb, g, l1, l2)["Z"] / Zref - 1)
    # the wall integral of a vacuum line at low frequency: I = 1 everywhere, both stubs in parallel by inductance
    lo = two_stub_port(1e3, a, bb, g, l1, l2)
    I1, I2 = L2 / (L1 + L2), L1 / (L1 + L2)
    G = sum(Ii ** 2 * ((1 / (2 * math.pi)) * (1 / a + 1 / bb) * Li + math.log(bb / a) / (2 * math.pi))
            for Ii, Li in ((I1, L1), (I2, L2)))
    out["coax_gamma_static"] = abs(lo["Gamma"] / G - 1)
    # a filled shorted stub: Z = -i Zc tan(kl) by the section transfer, and its resonance is a pole of Z
    mu = 4.0 + 0.4j
    r = shorted_stub_resonance(l1, mu)
    out["stub_resonance_Q"] = abs(r["Q"] * 0.1 - 1)     # Q ~ 1/tan_m = 10 (first order)
    # ring core and sleeve integrals of a constant permeability
    out["ring_core_constant"] = abs(ring_core_dZ(1e5, 0.1, 0.08, 0.12, lambda r: 40.0 + 3.0j) /
                                    (-1j * 2 * math.pi * 1e5 * MU0 * 0.1 / (2 * math.pi) * (39.0 + 3.0j) *
                                     math.log(0.12 / 0.08)) - 1)
    return out
