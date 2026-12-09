// Pointwise magnetic constitutive kernels of the static engines. Internal: not installed.
//
// One quadrature point of a magnetic material: the flux F = H(B) entering the residual, its tangent dH/dB, the
// secant reluctivity and the energy (merit) density, from a B-H law (`law`) or a constant reluctivity (`nu_lin`, used
// when `law` is null). Each engine has its own form, because the two do not compute the same expressions:
//   - the 3D form (model3d.cpp): the vector F and the matrix tangent;
//   - the 2D form (axi_poloidal.cpp): the scalars nu, dnu/d(B^2) and w at the point, and the projections of F and of
//     the tangent on the curls b_i of the basis functions, in the engine's order: nu (B . b_i) and
//     nu (b_i . b_j) + 2 dnu (B . b_i)(B . b_j). A vector F dotted with b_i afterwards rounds differently.
//
// Without a background (Bbg == nullptr) every kernel is the call site's own expression, operation for operation, with
// the |B| that the call site computes (cnorm, Bnorm: MFEM's Norml2 or std::sqrt(c . c)), so the engines' results do
// not change in a single bit by calling them, on a platform where the compiler does not fuse a multiplication and an
// addition within one expression (x86-64 without FMA, the reference platform). A compiler that does (clang with FMA,
// as on arm64) may round the 2D residual differently in the last digit, because the kernel returns nu (B . b_i) and
// the caller subtracts the load.
//
// With a background B_bg (the reduced-field formulation in a magnetic region: u is the reaction potential, the total
// field is B_tot = B_bg + curl u), the law, its tangent and its secant are evaluated at B_tot, and
//   F = H(B_tot) - nu_vac B_bg,        merit w(B_tot) - w(B_bg) - nu_vac B_bg . curl u,
// whose derivative in curl u is F (zero merit at curl u = 0). In vacuum the background cancels analytically and the
// branch without a background applies. The cnorm / Bnorm argument is not used in this branch.
//
// No MFEM type: the axisymmetric engine and the unit tests use these without MFEM.
#pragma once

#include <cmath>

#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/units.hpp"

namespace axmp::magnetic {

// The vacuum reluctivity nu_vac = 1/mu0 (m/H).
inline constexpr double kNuVac = 1.0 / units::mu0;

inline double dot3(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm3(const double v[3]) { return std::sqrt(dot3(v, v)); }

// ------------------------------------------------------------------------------------------------------------ 3D form
// Common arguments:
//   law     the element's B-H law; nullptr for a constant reluctivity nu_lin
//   nu_lin  the constant reluctivity, used only when law == nullptr
//   c       curl u at the point (the reaction field)
//   cnorm   |c| as the call site computes it, used as given when Bbg == nullptr
//   Bbg     the background flux density at the point, or nullptr when there is none

// F = nu(|c|) c without a background, H(B_tot) - nu_vac B_bg with one. F may alias c.
inline void flux_3d(const BHLaw* law, double nu_lin, const double c[3], double cnorm, const double* Bbg, double F[3]) {
  if (!Bbg) {
    const double nu = law ? law->nu(cnorm) : nu_lin;  // before F is written: F may be c
    for (int i = 0; i < 3; ++i) F[i] = c[i] * nu;
    return;
  }
  const double Bt[3] = {Bbg[0] + c[0], Bbg[1] + c[1], Bbg[2] + c[2]};
  const double nu = law ? law->nu(norm3(Bt)) : nu_lin;
  for (int i = 0; i < 3; ++i) F[i] = nu * Bt[i] - kNuVac * Bbg[i];
}

// The tangent nu I + 2 dnu/d(B^2) B B^T, or with `secant` the secant nu I, at B = c (no background) or B = B_tot; a
// constant reluctivity gives nu_lin I.
inline void tangent_3d(const BHLaw* law, double nu_lin, const double c[3], double cnorm, const double* Bbg,
                       bool secant, double K[3][3]) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) K[i][j] = 0.0;
  if (!law) {
    for (int i = 0; i < 3; ++i) K[i][i] = nu_lin;
    return;
  }
  double Bt[3];
  const double* B = c;
  double b = cnorm;
  if (Bbg) {
    for (int i = 0; i < 3; ++i) Bt[i] = Bbg[i] + c[i];
    B = Bt;
    b = norm3(Bt);
  }
  const double nu = law->nu(b);
  for (int i = 0; i < 3; ++i) K[i][i] = nu;
  if (secant) return;
  const double d2 = 2.0 * law->dnu_dB2(b);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) K[i][j] += d2 * B[i] * B[j];
}

// The secant reluctivity nu(|B|) at B = c (no background) or B = B_tot; nu_lin without a law.
inline double secant_nu_3d(const BHLaw* law, double nu_lin, const double c[3], double cnorm, const double* Bbg) {
  if (!law) return nu_lin;
  if (!Bbg) return law->nu(cnorm);
  const double Bt[3] = {Bbg[0] + c[0], Bbg[1] + c[1], Bbg[2] + c[2]};
  return law->nu(norm3(Bt));
}

// The energy density w(|c|) (law) or nu_lin c2 / 2 without a background, c2 = c . c as the call site computes it; the
// merit density with one.
inline double energy_density_3d(const BHLaw* law, double nu_lin, const double c[3], double cnorm, double c2,
                                const double* Bbg) {
  if (!Bbg) return law ? law->energy(cnorm) : 0.5 * nu_lin * c2;
  const double bc = dot3(Bbg, c);
  if (!law) return 0.5 * nu_lin * dot3(c, c) + (nu_lin - kNuVac) * bc;
  const double Bt[3] = {Bbg[0] + c[0], Bbg[1] + c[1], Bbg[2] + c[2]};
  return law->energy(norm3(Bt)) - law->energy(norm3(Bbg)) - kNuVac * bc;
}

// ------------------------------------------------------------------------------------------------------------ 2D form
// The meridional components (r, z) of one quadrature point.
struct Point2D {
  double Br, Bz;  // the field the law is evaluated at: B[u] without a background, B_tot = B_bg + B[u] with one
  double nu;      // nu(|B|) of the law, or nu_lin
  double dnu;     // d nu / d(B^2) at |B| (0 without a law)
  double w;       // the energy density without a background, the merit density with one
  double sr, sz;  // the subtracted term nu_vac B_bg (0, 0 without a background)
  bool bg;        // a background is present
};

// (Br, Bz) = B[u]; Bnorm = |B[u]| as the call site computes it, used as given when Bbg == nullptr;
// Bbg = {B_bg,r, B_bg,z} or nullptr.
inline Point2D point_2d(const BHLaw* law, double nu_lin, double Br, double Bz, double Bnorm, const double* Bbg) {
  Point2D p;
  if (!Bbg) {
    p.Br = Br;
    p.Bz = Bz;
    if (law) {
      p.nu = law->nu(Bnorm);
      p.dnu = law->dnu_dB2(Bnorm);
      p.w = law->energy(Bnorm);
    } else {
      p.nu = nu_lin;
      p.dnu = 0.0;
      p.w = 0.5 * p.nu * Bnorm * Bnorm;
    }
    p.sr = p.sz = 0.0;
    p.bg = false;
    return p;
  }
  p.Br = Bbg[0] + Br;
  p.Bz = Bbg[1] + Bz;
  const double bt = std::sqrt(p.Br * p.Br + p.Bz * p.Bz);
  const double bc = Bbg[0] * Br + Bbg[1] * Bz;  // B_bg . B[u]
  if (law) {
    p.nu = law->nu(bt);
    p.dnu = law->dnu_dB2(bt);
    p.w = law->energy(bt) - law->energy(std::sqrt(Bbg[0] * Bbg[0] + Bbg[1] * Bbg[1])) - kNuVac * bc;
  } else {
    p.nu = nu_lin;
    p.dnu = 0.0;
    p.w = 0.5 * nu_lin * (Br * Br + Bz * Bz) + (nu_lin - kNuVac) * bc;
  }
  p.sr = kNuVac * Bbg[0];
  p.sz = kNuVac * Bbg[1];
  p.bg = true;
  return p;
}

// B . b, with B the point's field (B[u], or B_tot with a background).
inline double proj_2d(const Point2D& p, double br, double bz) { return p.Br * br + p.Bz * bz; }

// F . b: nu (B . b), less nu_vac B_bg . b with a background.
inline double residual_2d(const Point2D& p, double br, double bz) {
  if (!p.bg) return p.nu * proj_2d(p, br, bz);
  return p.nu * proj_2d(p, br, bz) - (p.sr * br + p.sz * bz);
}

// b_i . (dH/dB) b_j = nu (b_i . b_j) + 2 dnu (B . b_i)(B . b_j).
inline double tangent_2d(const Point2D& p, double bri, double bzi, double brj, double bzj) {
  const double bi = proj_2d(p, bri, bzi), bj = proj_2d(p, brj, bzj);
  return p.nu * (bri * brj + bzi * bzj) + 2.0 * p.dnu * bi * bj;
}

// ------------------------------------------------------------------------------------- forces and the interior stress
// The magnetic traction on a face of a magnetic body (docs/physics/forces.md, "Bodies in contact"). n is the body's
// outward normal of any length: the traction is homogeneous of degree one in n, so a normal of length dA gives t dA.
// Bb, Bo: the flux density on the body's side and on the other side; nub, nuo: their secant reluctivities (kinds 1
// and 2 only).
//   kind 0, the other side is not magnetic: the vacuum Maxwell traction [(Bo . n) Bo - |Bo|^2 n / 2] / mu0;
//   kind 1, the other side is magnetic material of another body (a contact): the virtual-gap traction, the stress of
//     an infinitesimal vacuum gap, [(B_g . u) B_g - |B_g|^2 u / 2] / mu0 with u = n / |n|, B_g = B_n u + mu0 H_t,
//     B_n the mean of the two sides' normal components (continuous in the potential formulations) and H_t the
//     tangential H of the side with the lower secant permeability, the mean of the two at equal permeability (H_t is
//     only weakly continuous; the choice is symmetric, so the two bodies' tractions are opposite at every point);
//     t_b and t_o are the same traction with the body's and with the other side's H_t (their spread bounds the
//     choice's effect), Ht_jump2 = |H_t,b - H_t,o|^2 and Hg2 = |B_g|^2 / mu0^2 (per unit area);
//   kind 2, the other side is a superconductor: B_n = 0 in the gap, t = -(mu0 |H_t,b|^2 / 2) u (gap_pressure).
// The force on the other body is minus t at the same point (kinds 1 and 2).
struct FaceTraction {
  double t[3] = {0.0, 0.0, 0.0};
  double t_b[3] = {0.0, 0.0, 0.0}, t_o[3] = {0.0, 0.0, 0.0};
  double Ht_jump2 = 0.0, Hg2 = 0.0;
};

// mu0 |H_t|^2 / 2 with H = nu B and H_t its part tangential to n (any length): the pressure of a vanishing vacuum gap
// between magnetic material (B, nu) and a superconductor, the same on both faces.
inline double gap_pressure(const double B[3], double nu, const double n[3]) {
  const double nl = norm3(n);
  if (!(nl > 0)) return 0.0;
  const double Bn = dot3(B, n) / nl;
  double Ht2 = 0.0;
  for (int k = 0; k < 3; ++k) {
    const double h = nu * (B[k] - Bn * n[k] / nl);
    Ht2 += h * h;
  }
  return 0.5 * units::mu0 * Ht2;
}

inline FaceTraction face_traction(int kind, const double Bb[3], const double Bo[3], double nub, double nuo,
                                  const double n[3]) {
  FaceTraction r;
  if (kind == 0) {
    const double bn = Bo[0] * n[0] + Bo[1] * n[1] + Bo[2] * n[2];
    const double b2 = Bo[0] * Bo[0] + Bo[1] * Bo[1] + Bo[2] * Bo[2];
    for (int k = 0; k < 3; ++k) r.t[k] = (Bo[k] * bn - 0.5 * b2 * n[k]) / units::mu0;
    return r;
  }
  if (kind == 2) {
    const double p = gap_pressure(Bb, nub, n);
    for (int k = 0; k < 3; ++k) r.t[k] = -p * n[k];
    return r;
  }
  const double nl = norm3(n);
  if (!(nl > 0)) return r;
  const double u[3] = {n[0] / nl, n[1] / nl, n[2] / nl};
  auto tangential_H = [&u](const double B[3], double nu, double Ht[3]) {
    const double Hn = nu * dot3(B, u);
    for (int k = 0; k < 3; ++k) Ht[k] = nu * B[k] - Hn * u[k];
  };
  double Htb[3], Hto[3], Htm[3];
  tangential_H(Bb, nub, Htb);
  tangential_H(Bo, nuo, Hto);
  for (int k = 0; k < 3; ++k) Htm[k] = 0.5 * (Htb[k] + Hto[k]);
  const double Bn = 0.5 * (dot3(Bb, u) + dot3(Bo, u));
  // the lower secant permeability is the larger reluctivity; at a tie the mean, so that both bodies take one H_t
  const double* Ht = nub > nuo ? Htb : nub < nuo ? Hto : Htm;
  auto gap = [&](const double* H, double out[3]) {
    const double Bg[3] = {Bn * u[0] + units::mu0 * H[0], Bn * u[1] + units::mu0 * H[1], Bn * u[2] + units::mu0 * H[2]};
    const double Bg2 = dot3(Bg, Bg);
    for (int k = 0; k < 3; ++k) out[k] = (Bn * Bg[k] - 0.5 * Bg2 * u[k]) / units::mu0 * nl;
    return Bg2;
  };
  const double Bg2 = gap(Ht, r.t);
  gap(Htb, r.t_b);
  gap(Hto, r.t_o);
  for (int k = 0; k < 3; ++k) r.Ht_jump2 += (Htb[k] - Hto[k]) * (Htb[k] - Hto[k]);
  r.Hg2 = Bg2 / (units::mu0 * units::mu0);
  return r;
}

// The part of the total (divergence-free) stress that the field carries inside magnetic material, the interior
// magnetic stress tau = sym(H B^T) - pi I (docs/physics/forces.md, "Magnetic loads for the mechanics"), for the
// field pair (H, B) and the pressure pi: mu0 |H|^2 / 2 in the dipole (Kelvin) form, H . B - w(B) in the Minkowski form.
// The elastic law acts on the total stress less tau.
inline void interior_stress(const double H[3], const double B[3], double pi_, double tau[3][3]) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) tau[i][j] = 0.5 * (H[i] * B[j] + H[j] * B[i]) - (i == j ? pi_ : 0.0);
}

}  // namespace axmp::magnetic
