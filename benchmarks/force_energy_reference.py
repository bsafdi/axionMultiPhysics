"""Closed-form and independent references for magnetic energies, co-energies, interaction potentials and forces.

Python (numpy and scipy) only; nothing here calls or copies engine code. It builds on the laws, the ellipsoid closed
form and the harmonic backgrounds of `nonlinear_magnetic_reference.py`, and on the independent scalar-potential
solver of `nonlinear_shell_solver.py`. The tests of the engines' energy, co-energy, interaction-potential and force
outputs compare with what this module computes.

Definitions (docs/design_format.md and the design note's section 6.1; nu0 = 1/mu0):

* **Stored energy** W = int w(B) dV, w(B) = int_0^B H dB'; **co-energy** W' = int w*(H) dV, w*(H) = H B - w(B). With no
  background and all currents in windings, W + W' = int H . B dV = int J . A dV = sum_k I_k Lambda_k (the linkages
  of the windings), dW'/dI_k = Lambda_k at fixed geometry, and the force at fixed currents is +dW'/dx.
* **Interaction potential** with a background B_bg (A_bg its vector potential), u the reaction potential,
  B_tot = B_bg + curl u:

      Pi_c = int [ w(B_tot) - nu0 |B_bg|^2 / 2 - nu0 B_bg . curl u ] dV - int J . (u + A_bg) dV

  over all space, the elements of superconducting bodies included (there B_tot = 0, so their integrand is
  nu0 |B_bg|^2 / 2). Minus its derivative under a rigid displacement of the whole device is the force on it at
  fixed currents, fixed fluxoids, and (with the Lagrangian term +I_c Lambda_c of each persistent circuit) fixed
  linkages. By the envelope theorem, for a background of strength b along a fixed field shape,
  dPi_c/db = -(the device's moment along the field), so for a uniform background B0 e_z:

      Pi_c(B0) = -int_0^B0 m_z(b) db.

  For a linear body without windings Pi_c = -(1/2) int M . B_bg dV.

Contents:

* `ellipsoid_interaction_potential`: Pi_c of an ellipsoid of any monotone law in a uniform background along a
  principal axis, -V int_0^B0 M(b) db with M from `nonlinear_magnetic_reference.ellipsoid_axial` (exact).
* `linear_sphere_harmonic`: Pi_c, moment, axial force, the superconductor part of Pi_c and the exterior part beyond a
  radius, for a sphere of linear permeability (mu_r = 0: an ideal superconductor, B = 0 inside) in an axisymmetric
  harmonic background sum_l beta_l grad(r^l P_l): order l responds with the susceptibility
  chi_l = (2l+1)(mu_r - 1)/(l mu_r + l + 1) (Jackson, problem 5.17 generalized to order l), orders do not mix, and
  Pi_c = -(2 pi / mu0) sum_l l (mu_r - 1)/(l mu_r + l + 1) beta_l^2 a^(2l+1) (exact).
* `nonlinear_sphere_harmonic`: Pi_c, moment and axial force of a sphere of a nonlinear law in a harmonic background,
  from the dual (scalar-potential) solver: Pi_c = -min Pi_s - int_body [w*(|H_bg|) - mu0 |H_bg|^2 / 2] dV, where Pi_s
  is that solver's functional (it subtracts the law's own w*(|H_bg|) inside the body). Checked here against the two
  closed forms above. The axial force on any body in a background whose gradient is constant (orders l <= 2) is
  exactly F = G m (Kelvin force; the body's own field exerts no net force on it).
* `split_sphere_forces`: the force between the two halves of a uniformly magnetized sphere (any law: the ellipsoid's
  interior is uniform) in a uniform background, as the gap-opening force of an infinitesimal vacuum gap (the
  virtual gap; B_n and H_t of the gap equal the body's): cut across the field, the halves attract with
  pi a^2 mu0 M^2 / 4; cut along the field, they repel with pi a^2 mu0 M^2 / 8. Both from the vacuum Maxwell stress
  on the closed surface of one half (the curved face in the exterior field, the flat face in the gap), integrated
  here in closed form and checked by quadrature.
* `sphere_mean_stress`: the volume-mean stress of a sphere loaded on its surface by the vacuum Maxwell traction of
  that exterior field, sigma_bar = (1/V) int t (x) x dA (exact for any body in equilibrium under surface tractions,
  by the divergence theorem), and the mean strain of a homogeneous isotropic elastic sphere, eps_bar = S : sigma_bar
  (Hill's mean-strain theorem; the displacement enters only through (1/V) int sym(u (x) n) dA).
* `toroid_energy_coenergy`: W and W' of a ring core of rectangular cross-section in the toroidal field of a
  poloidal winding that encloses it: H = NI / (2 pi r) whatever the material (Ampere's law), so W and W' are
  one-dimensional integrals of w(B(H)) and w*(H).
* `winding_moment`: the magnetic moment of an azimuthal winding of rectangular cross-section with a uniform current
  density, m = NI pi (r0^2 + r0 r1 + r1^2) / 3; in a uniform background its Pi_c changes by exactly -m B0, and in a
  background with a constant gradient it feels F_z = G m.
* `gap_fit`: the fit F(g) = F0 / (1 + g / g_c)^2 of a gap sweep in a closed magnetic circuit at fixed ampere-turns
  (the iron path of length L and permeability mu_r in series with the gap: g_c = L / mu_r), and its extrapolation to
  contact.

Units are SI throughout. Usage (writes benchmarks/records/force_energy_reference.json, the numbers the tests use):

    python benchmarks/force_energy_reference.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import integrate, optimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nonlinear_magnetic_reference as nmr

MU0 = nmr.MU0
RECORD = HERE / "records" / "force_energy_reference.json"


# ------------------------------------------------------------------------------------------ ellipsoid, uniform field
def ellipsoid_onset_B0(law: nmr.Law, N: float) -> float | None:
    """The background at which the interior of an ellipsoid reaches the knee of a knee law (None for other laws)."""
    if not isinstance(law, nmr.KneeLaw):
        return None
    Bs = law.B_sat
    return MU0 * (1 - N) * float(law.H(np.array(Bs))) + N * Bs


def ellipsoid_magnetization(law: nmr.Law, N: float, B0: float) -> float:
    return nmr.ellipsoid_axial(law, N, B0)["M_A_per_m"]


def ellipsoid_interaction_potential(law: nmr.Law, N: float, B0: float, volume: float) -> float:
    """Pi_c = -V int_0^B0 M(b) db (J): exact for an ellipsoid along a principal axis."""
    onset = ellipsoid_onset_B0(law, N)
    pts = [onset] if onset is not None and 0 < onset < abs(B0) else None
    val, _ = integrate.quad(lambda b: ellipsoid_magnetization(law, N, b), 0.0, abs(B0), points=pts, limit=400,
                            epsabs=0.0, epsrel=1e-13)
    return -volume * val


# ------------------------------------------------------------------------------------------ linear sphere, harmonics
def chi_l(mu_r: float, l: int) -> float:
    """M = (chi_l / mu0) B_bg,l inside a sphere of relative permeability mu_r (mu_r = 0: ideal superconductor)."""
    return (2 * l + 1) * (mu_r - 1) / (l * mu_r + l + 1)


def harmonic_energy_integral(beta: float, l: int, a: float) -> float:
    """int over the ball r < a of |beta grad(r^l P_l)|^2 dV = beta^2 4 pi l a^(2l+1) / (2l+1)."""
    return beta * beta * 4 * math.pi * l * a ** (2 * l + 1) / (2 * l + 1)


def linear_sphere_harmonic(mu_r: float, a: float, beta: dict, exterior_radius: float | None = None) -> dict:
    """Sphere of radius a and linear permeability mu_r (0: ideal superconductor) at the origin in the background
    sum_l beta_l grad(r^l P_l(cos theta)) (beta_1 = B0, beta_2 = G/2). Exact."""
    V = 4 * math.pi * a ** 3 / 3
    Pi = 0.0
    body = 0.0
    for l, b in beta.items():
        I = harmonic_energy_integral(b, l, a)
        Pi += -chi_l(mu_r, l) * I / (2 * MU0)
        body += I / (2 * MU0)
    B0 = beta.get(1, 0.0)
    G = 2 * beta.get(2, 0.0)
    m = V * chi_l(mu_r, 1) * B0 / MU0  # the dipole moment (A m^2), m_z = V M_z
    out = {"mu_r": mu_r, "a_m": a, "beta": {str(k): v for k, v in beta.items()}, "volume_m3": V,
           "interaction_potential_J": Pi, "moment_A_m2": m, "Fz_N": G * m,
           "superconductor_part_J": body if mu_r == 0 else None,
           "interaction_potential_without_body_J": Pi - body if mu_r == 0 else None}
    if exterior_radius is not None:
        # energy of the reaction field beyond R: each exterior order l contributes; the dipole alone when beta has
        # only l = 1. Order l: reaction potential outside ~ r^-(l+1); its energy beyond R in closed form.
        ext = 0.0
        for l, b in beta.items():
            # outside the sphere the reaction is b X_l a^(2l+1) grad(r^-(l+1) P_l), X_l = -l (mu_r - 1)/(l mu_r + l + 1);
            # int_{r > R} |grad(r^-(l+1) P_l)|^2 dV = (l + 1) R^-(2l+1) 4 pi / (2l + 1)
            X = -l * (mu_r - 1) / (l * mu_r + l + 1)
            coef = b * X * a ** (2 * l + 1)
            ext += coef * coef * (l + 1) * exterior_radius ** (-(2 * l + 1)) * 4 * math.pi / (2 * l + 1) / (2 * MU0)
        out["exterior_radius_m"] = exterior_radius
        out["exterior_part_J"] = ext
    return out


def dipole_exterior_energy(m: float, R: float) -> float:
    """int_{r > R} |B_dipole|^2 / (2 mu0) dV = mu0 m^2 / (12 pi R^3)."""
    return MU0 * m * m / (12 * math.pi * R ** 3)


# ------------------------------------------------------------------------------------------ nonlinear sphere (dual)
def _body_correction(law: nmr.Law, bg: nmr.Background, a: float, n: int = 64) -> float:
    """int over the ball r < a of [w*(|H_bg|) - mu0 |H_bg|^2 / 2] dV (Gauss-Legendre in r and cos theta)."""
    xr, wr = np.polynomial.legendre.leggauss(n)
    xc, wc = np.polynomial.legendre.leggauss(n)
    r = 0.5 * a * (xr + 1)
    wr = 0.5 * a * wr
    tot = 0.0
    for ri, wri in zip(r, wr):
        rho, z = ri * np.sqrt(1 - xc ** 2), ri * xc
        Br, Bz = bg.B(rho, z)
        H = np.hypot(Br, Bz) / MU0
        f = np.asarray(law.coenergy(H), dtype=float) - MU0 * H ** 2 / 2
        tot += wri * ri * ri * 2 * math.pi * float(np.sum(wc * f))
    return tot


def nonlinear_sphere_harmonic(law: nmr.Law, a: float, bg: nmr.Background, levels=(32, 64)) -> dict:
    """Pi_c, moment and axial force of a sphere of `law` in a harmonic background, from the dual solver at two grids
    (n_theta = levels); the finer value is reported with the difference of the two as its error estimate."""
    import nonlinear_shell_solver as nss
    rows = []
    corr = _body_correction(law, bg, a)
    for n in levels:
        s = nss.solve_shell(law, 0.0, a, bg, n_theta=n)
        if not s.converged:
            raise RuntimeError(f"dual solver did not converge at n_theta = {n}")
        rows.append({"n_theta": n, "interaction_potential_J": -s.coenergy_J - corr, "moment_A_m2": s.dipole_moment_A_m2()})
    G = 2 * bg.beta.get(2, 0.0)
    f, c = rows[-1], rows[-2]
    return {"law": law.name, "a_m": a, "beta": {str(k): v for k, v in bg.beta.items()},
            "interaction_potential_J": f["interaction_potential_J"],
            "interaction_potential_error_J": abs(f["interaction_potential_J"] - c["interaction_potential_J"]),
            "moment_A_m2": f["moment_A_m2"], "moment_error_A_m2": abs(f["moment_A_m2"] - c["moment_A_m2"]),
            "Fz_N": G * f["moment_A_m2"], "levels": rows}


# ------------------------------------------------------------------------------------------ split sphere, virtual gap
def sphere_surface_field(B0: float, M: float) -> tuple[float, float]:
    """(p, q): on the outside of a uniformly magnetized sphere in a uniform field B0 e_z, B_r = p cos(theta) and
    B_theta = -q sin(theta), p = B0 + 2 mu0 M / 3 (= B_in), q = B0 - mu0 M / 3 (= mu0 H_in)."""
    return B0 + 2 * MU0 * M / 3, B0 - MU0 * M / 3


def split_sphere_forces(B0: float, M: float, a: float) -> dict:
    """Gap-opening forces between the halves of a uniformly magnetized sphere (magnetization M along B0 e_z)."""
    p, q = sphere_surface_field(B0, M)
    # cut across the field (plane z = 0): on the upper half; curved face + flat face (gap field B_in e_z)
    curved_perp = math.pi * a * a / (4 * MU0) * (p * p + 2 * p * q - q * q)
    flat_perp = -math.pi * a * a * p * p / (2 * MU0)
    # cut along the field (plane x = 0): x component on the half x > 0; flat face gap field mu0 H_in e_z
    curved_par = math.pi * a * a / (8 * MU0) * (p * p - 3 * q * q - 2 * p * q)
    flat_par = math.pi * a * a * q * q / (2 * MU0)
    return {"p_T": p, "q_T": q, "M_A_per_m": M,
            "across_field": {"Fz_upper_half_N": curved_perp + flat_perp, "curved_face_N": curved_perp,
                             "contact_face_N": flat_perp, "closed_form_N": -math.pi * a * a * MU0 * M * M / 4},
            "along_field": {"Fx_half_x_positive_N": curved_par + flat_par, "curved_face_N": curved_par,
                            "contact_face_N": flat_par, "closed_form_N": math.pi * a * a * MU0 * M * M / 8}}


def _traction_sphere(p: float, q: float, theta):
    """(t_r, t_theta) of the vacuum Maxwell stress on the sphere's outer surface (outward normal e_r)."""
    Br, Bt = p * np.cos(theta), -q * np.sin(theta)
    return (Br * Br - Bt * Bt) / (2 * MU0), Br * Bt / MU0


def split_sphere_forces_quadrature(B0: float, M: float, a: float, n: int = 64) -> dict:
    """The same forces by Gauss quadrature of the traction over the closed surface of one half (self-check)."""
    p, q = sphere_surface_field(B0, M)
    x, w = np.polynomial.legendre.leggauss(n)
    # across: upper half, theta in [0, pi/2]
    th = 0.25 * math.pi * (x + 1)
    wt = 0.25 * math.pi * w
    tr, tt = _traction_sphere(p, q, th)
    tz = tr * np.cos(th) - tt * np.sin(th)
    Fz = float(np.sum(wt * tz * 2 * math.pi * a * a * np.sin(th)))
    Fz += -math.pi * a * a * p * p / (2 * MU0)
    # along: half x > 0, theta in [0, pi], phi in [-pi/2, pi/2]
    th = 0.5 * math.pi * (x + 1)
    wt = 0.5 * math.pi * w
    ph = 0.5 * math.pi * x
    wp = 0.5 * math.pi * w
    T, P = np.meshgrid(th, ph, indexing="ij")
    WT = np.outer(wt, wp)
    tr, tt = _traction_sphere(p, q, T)
    tx = (tr * np.sin(T) + tt * np.cos(T)) * np.cos(P)
    Fx = float(np.sum(WT * tx * a * a * np.sin(T)))
    Fx += math.pi * a * a * q * q / (2 * MU0)
    return {"across_field_Fz_N": Fz, "along_field_Fx_N": Fx}


def cone_split_force(B0: float, M: float, a: float, beta: float, n: int = 96) -> dict:
    """Axial gap-opening force on the polar piece theta < beta of a uniformly magnetized sphere cut by the cone
    theta = beta (apex at the centre), in a uniform field B0 e_z: the curved cap in the exterior field (quadrature)
    plus the cone in the gap field B_g = B_n n + mu0 H_t t (uniform; B_n = -B_in sin(beta), mu0 H_t = mu0 H_in
    cos(beta)). beta = pi/2 is the half sphere. The cone's tangential H makes it an axisymmetric contact on which the
    vacuum formula with the material's own B_t (B_in cos(beta)) is wrong: `material_side_N` is that value."""
    p, q = sphere_surface_field(B0, M)
    x, w = np.polynomial.legendre.leggauss(n)
    th = 0.5 * beta * (x + 1)
    wt = 0.5 * beta * w
    tr, tt = _traction_sphere(p, q, th)
    tz = tr * np.cos(th) - tt * np.sin(th)
    cap = float(np.sum(wt * tz * 2 * math.pi * a * a * np.sin(th)))
    sb, cb = math.sin(beta), math.cos(beta)
    n_rho, n_z = cb, -sb            # outward normal of the polar piece on the cone (e_theta)
    t_rho, t_z = sb, cb             # the cone's meridian tangent (e_r)
    Bn = -p * sb
    Bg_rho, Bg_z = Bn * n_rho + q * cb * t_rho, Bn * n_z + q * cb * t_z
    B2 = Bg_rho ** 2 + Bg_z ** 2
    area = math.pi * a * a * sb
    cone = (Bn * Bg_z - 0.5 * B2 * n_z) / MU0 * area
    mat = (Bn * p - 0.5 * p * p * n_z) / MU0 * area   # vacuum formula with the interior B = p e_z
    return {"beta_rad": beta, "Fz_polar_piece_N": cap + cone, "cap_N": cap, "contact_face_N": cone,
            "contact_length_m": a, "material_side_N": cap + mat}


# ------------------------------------------------------------------------------------------ mechanics: mean stress
def sphere_mean_stress(p: float, q: float) -> dict:
    """Volume-mean stress (Pa) of a sphere under the vacuum Maxwell traction of the field of `sphere_surface_field`:
    sigma_bar_zz = (3 p^2 - 2 q^2 + 4 p q) / (10 mu0), sigma_bar_xx = sigma_bar_yy = (p^2 - 4 q^2 - 2 p q) / (10 mu0)."""
    return {"zz": (3 * p * p - 2 * q * q + 4 * p * q) / (10 * MU0), "xx": (p * p - 4 * q * q - 2 * p * q) / (10 * MU0)}


def sphere_mean_stress_quadrature(p: float, q: float, n: int = 64) -> dict:
    x, w = np.polynomial.legendre.leggauss(n)
    th = 0.5 * math.pi * (x + 1)
    wt = 0.5 * math.pi * w
    tr, tt = _traction_sphere(p, q, th)
    tz = tr * np.cos(th) - tt * np.sin(th)
    trho = tr * np.sin(th) + tt * np.cos(th)
    dA = 2 * math.pi * np.sin(th)  # times a^2; z = a cos, rho = a sin; V = 4 pi a^3 / 3
    zz = float(np.sum(wt * tz * np.cos(th) * dA)) / (4 * math.pi / 3)
    xx = float(np.sum(wt * trho * np.sin(th) * dA)) / (4 * math.pi / 3) / 2
    return {"zz": zz, "xx": xx}


def sphere_interior_stress(law: nmr.Law, B0: float, form: str = "dipole") -> dict:
    """The interior magnetic stress tau = sym(H B^T) - pi I of a uniformly magnetized sphere (B_in and H_in along z,
    from `ellipsoid_axial`), with pi = mu0 |H|^2 / 2 ("dipole", the Kelvin form) or pi = H . B - w(B) ("minkowski").
    Both reduce to the vacuum Maxwell stress as M -> 0. Returns the zz and xx (= yy) components (Pa)."""
    st = nmr.ellipsoid_axial(law, 1 / 3, B0)
    B, H = st["B_T"], st["H_A_per_m"]
    if form == "dipole":
        pi = MU0 * H * H / 2
    elif form == "minkowski":
        pi = H * B - float(law.w(np.array(B)))
    else:
        raise ValueError("form: 'dipole' or 'minkowski'")
    return {"zz": H * B - pi, "xx": -pi, "B_in_T": B, "H_in_A_per_m": H}


def sphere_mean_strain_with_interior_stress(law: nmr.Law, B0: float, E: float, nu: float, form: str = "dipole") -> dict:
    """Hill's theorem for the mechanics loads of a magnetic body: the surface traction of the vacuum Maxwell stress
    plus the volume load -int tau : e(v). With v linear, int C : e(u) dV = int sym(t (x) x) dA - int tau dV, so the
    mean elastic strain is S : (sigma_bar_surface - tau) for the sphere's uniform tau; the volume mean of the total
    stress t = C : e(u) + tau is sigma_bar_surface whatever the form."""
    M = ellipsoid_magnetization(law, 1 / 3, B0)
    p, q = sphere_surface_field(B0, M)
    sig = sphere_mean_stress(p, q)
    tau = sphere_interior_stress(law, B0, form)
    el = {"zz": sig["zz"] - tau["zz"], "xx": sig["xx"] - tau["xx"]}
    return {"mean_total_stress_Pa": sig, "tau_Pa": {"zz": tau["zz"], "xx": tau["xx"]}, "mean_elastic_stress_Pa": el,
            "mean_strain": mean_strain(el, E, nu), "S_tau": mean_strain({"zz": tau["zz"], "xx": tau["xx"]}, E, nu),
            "mean_strain_surface_only": mean_strain(sig, E, nu)}


def mean_strain(sig: dict, E: float, nu: float) -> dict:
    """Isotropic compliance applied to an axisymmetric mean stress (xx = yy)."""
    return {"zz": (sig["zz"] - 2 * nu * sig["xx"]) / E, "xx": ((1 - nu) * sig["xx"] - nu * sig["zz"]) / E}


# ------------------------------------------------------------------------------------------ ring core (toroidal field)
def toroid_energy_coenergy(law: nmr.Law, NI: float, r_in: float, r_out: float, height: float) -> dict:
    """W and W' of a ring core r_in < r < r_out, |z| < height/2, in the field H = NI / (2 pi r)."""
    onset = None
    if isinstance(law, nmr.KneeLaw):
        Hs = float(law.H(np.array(law.B_sat)))
        rs = NI / (2 * math.pi * Hs)
        onset = rs if r_in < rs < r_out else None
    pts = [onset] if onset else None

    def dens(r, which):
        H = NI / (2 * math.pi * r)
        B = float(law.B_of_H(np.array(H)))
        return float(law.w(np.array(B))) if which == "w" else H * B - float(law.w(np.array(B)))

    W, _ = integrate.quad(lambda r: dens(r, "w") * 2 * math.pi * r * height, r_in, r_out, points=pts, limit=400,
                          epsabs=0.0, epsrel=1e-13)
    Wc, _ = integrate.quad(lambda r: dens(r, "c") * 2 * math.pi * r * height, r_in, r_out, points=pts, limit=400,
                           epsabs=0.0, epsrel=1e-13)
    # flux linkage of the winding through the core (one turn per ampere-turn: Lambda per turn x N = int B dA x N)
    Phi, _ = integrate.quad(lambda r: float(law.B_of_H(np.array(NI / (2 * math.pi * r)))) * height, r_in, r_out,
                            points=pts, limit=400, epsabs=0.0, epsrel=1e-13)
    return {"NI_A": NI, "energy_J": W, "coenergy_J": Wc, "core_flux_Wb": Phi, "saturation_radius_m": onset,
            "identity_W_plus_Wc_minus_NI_Phi_J": W + Wc - NI * Phi}


# ------------------------------------------------------------------------------------------ windings, gap fit
def winding_moment(r_range, NI: float) -> float:
    r0, r1 = r_range
    return NI * math.pi * (r0 * r0 + r0 * r1 + r1 * r1) / 3


def gap_fit(g, F) -> dict:
    """Least-squares fit of F(g) = F0 / (1 + g / g_c)^2 (relative residuals); F0 is the extrapolation to contact."""
    g, F = np.asarray(g, dtype=float), np.asarray(F, dtype=float)

    def res(x):
        F0, gc = x
        return (F0 / (1 + g / gc) ** 2 - F) / np.abs(F)

    x0 = [F[0] * (1 + g[0] / max(g[-1], 1e-12)) ** 2, max(g[-1], 1e-6)]
    sol = optimize.least_squares(res, x0, bounds=([-np.inf, 1e-9], [np.inf, np.inf]), xtol=1e-15, ftol=1e-15)
    F0, gc = sol.x
    return {"F0_N": float(F0), "g_c_m": float(gc), "max_relative_residual": float(np.max(np.abs(res(sol.x))))}


# ------------------------------------------------------------------------------------------ record
LAW_KNEE = {"mu_r": 1000.0, "B_sat": 2.0}
A_SPHERE = 0.1


def record() -> dict:
    knee = nmr.KneeLaw(LAW_KNEE["mu_r"], LAW_KNEE["B_sat"])
    a = A_SPHERE
    V = 4 * math.pi * a ** 3 / 3
    out: dict = {"units": "SI", "sphere_radius_m": a, "knee_law": LAW_KNEE}
    # 1. Pi_c of the knee sphere in a uniform background (closed form), with the dual solver as a check
    rows = []
    for B0 in (0.3, ellipsoid_onset_B0(knee, 1 / 3), 1.0, 3.0):
        Pi = ellipsoid_interaction_potential(knee, 1 / 3, B0, V)
        M = ellipsoid_magnetization(knee, 1 / 3, B0)
        rows.append({"B0_T": B0, "interaction_potential_J": Pi, "moment_A_m2": V * M, "M_A_per_m": M,
                     "B_in_T": nmr.ellipsoid_axial(knee, 1 / 3, B0)["B_T"]})
    out["knee_sphere_uniform"] = rows
    # 2. linear and superconducting spheres in a uniform field plus a gradient (exact)
    G = 0.5
    out["linear_sphere_gradient"] = [linear_sphere_harmonic(mu, a, {1: B0, 2: G / 2}, exterior_radius=0.5)
                                     for mu in (10.0, 0.0) for B0 in (0.3, 1.0)]
    out["linear_sphere_uniform_exterior"] = [dict(linear_sphere_harmonic(mu, a, {1: 1.0}, exterior_radius=R),
                                                  dipole_closed_form_J=dipole_exterior_energy(
                                                      linear_sphere_harmonic(mu, a, {1: 1.0})["moment_A_m2"], R))
                                             for mu in (10.0, 0.0) for R in (0.25, 0.5)]
    # 3. nonlinear spheres in the gradient background (dual solver)
    import nonlinear_shell_solver as nss
    table = nss.c1_table_law()  # the table of the cases (its last secant is 1/mu0)
    nl = []
    for name, law, B0s in (("knee", knee, (0.3, 0.68, 1.0)), ("table", table, (0.3, 1.0))):
        for B0 in B0s:
            r = nonlinear_sphere_harmonic(law, a, nmr.Background.gradient(B0, G))
            r["law"] = name
            r["B0_T"], r["G_T_per_m"] = B0, G
            nl.append(r)
    out["nonlinear_sphere_gradient"] = nl
    # 4. split sphere (virtual gap), knee law
    ss = []
    for B0 in (0.3, 1.0, 3.0):
        M = ellipsoid_magnetization(knee, 1 / 3, B0)
        r = split_sphere_forces(B0, M, a)
        r["B0_T"] = B0
        r["quadrature"] = split_sphere_forces_quadrature(B0, M, a)
        ss.append(r)
    out["split_sphere_knee"] = ss
    cs = []
    for B0 in (0.3, 1.0):
        M = ellipsoid_magnetization(knee, 1 / 3, B0)
        r = cone_split_force(B0, M, a, math.pi / 4)
        r["B0_T"] = B0
        cs.append(r)
    out["cone_split_knee"] = cs
    # 5. mean stress / strain of the knee sphere under its own Maxwell traction (E, nu of the mechanics cases)
    E, nu = 200e9, 0.29
    ms = []
    for B0 in (0.3, 1.0):
        M = ellipsoid_magnetization(knee, 1 / 3, B0)
        p, q = sphere_surface_field(B0, M)
        sig = sphere_mean_stress(p, q)
        ms.append({"B0_T": B0, "E_Pa": E, "nu": nu, "mean_stress_Pa": sig,
                   "mean_stress_quadrature_Pa": sphere_mean_stress_quadrature(p, q),
                   "mean_strain": mean_strain(sig, E, nu)})
    out["sphere_mean_strain"] = ms
    hs = []
    for B0 in (0.3, 1.0, 3.0):
        for form in ("dipole", "minkowski"):
            r = sphere_mean_strain_with_interior_stress(knee, B0, E, nu, form)
            r.update({"B0_T": B0, "form": form, "E_Pa": E, "nu": nu})
            hs.append(r)
    weak = sphere_mean_strain_with_interior_stress(nmr.LinearLaw(1.001), 1.0, E, nu, "dipole")
    weak.update({"B0_T": 1.0, "form": "dipole", "mu_r": 1.001, "E_Pa": E, "nu": nu,
                 "bound_strain": 1e-4 * 1.0 / (2 * MU0 * E)})
    hs.append(weak)
    out["sphere_interior_stress"] = hs
    # 6. ring core in a toroidal field, knee law
    out["toroid_knee"] = [toroid_energy_coenergy(knee, NI, 0.1, 0.15, 0.05) for NI in (500.0, 1200.0, 5.0e4)]
    return out


if __name__ == "__main__":
    rec = record()
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(rec, indent=1) + "\n", "utf-8")
    print(json.dumps(rec, indent=1)[:6000])
