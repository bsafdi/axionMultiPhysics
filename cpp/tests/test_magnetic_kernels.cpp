// The pointwise magnetic kernels (cpp/src/magnetic_kernels.hpp), shared by the 3D static engine (vector form) and the
// axisymmetric static engine (scalar and projected form), checked point by point:
//   1. without a background, each kernel is today's expression of its call site, bit for bit (the engines' results
//      must not change when they call the kernels): the 3D residual `V *= nu(|B|)`, the 3D tangent and secant
//      (`K(i,i) = nu`, then `K(i,j) += 2 dnu/dB^2 B(i) B(j)`), the 3D energy density (`w(|B|)`, `0.5 nu B.B`), the
//      2D scalars and projections (`nu (B.b_i)`, `nu (b_i.b_j) + 2 dnu (B.b_i)(B.b_j)`); and the |B| the call site
//      passes is the one used (energy mode 1 passes sqrt(c.c), the other 3D sites MFEM's Norml2);
//   2. the residual is the derivative of the merit density and the tangent the derivative of the residual (central
//      differences), with and without a background, for a knee law, a table law and a constant reluctivity, at
//      random states that include a total field near zero, both sides of the knee close to it, the table's
//      continuation beyond its last point, and states where the reaction field and the total field lie on opposite
//      sides of the knee;
//   3. the background branch against its closed form: F = H(B_bg + c) - nu_vac B_bg, the law and its tangent evaluated
//      at the total field, the merit w(B_tot) - w(B_bg) - nu_vac B_bg.c (zero at c = 0), the background cancelling
//      in a region with the vacuum reluctivity;
//   4. the two forms describe one law: the 2D projections equal the 3D vector form dotted with b (to round-off).
// Bit-for-bit comparisons are made where the compiler contracts no multiply-add (x86-64 without -march, the
// reference platform); elsewhere they are made to a few ulp.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "../src/magnetic_kernels.hpp"
#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/units.hpp"

namespace mk = axmp::magnetic;
using axmp::BHLaw;

namespace {

#if defined(__x86_64__) && !defined(__FP_FAST_FMA)
constexpr bool kBitwise = true;
#else
constexpr bool kBitwise = false;
#endif

int failures = 0;
int checks = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    if (failures < 40) std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  }
}

std::uint64_t bits(double x) {
  std::uint64_t u;
  std::memcpy(&u, &x, sizeof u);
  return u;
}
// identical bits (the sign of a zero included) on the reference platform; within 4 ulp elsewhere
bool same(double a, double b) {
  if (kBitwise) return bits(a) == bits(b);
  if (a == b) return true;
  const double ulp = std::nextafter(std::max(std::fabs(a), std::fabs(b)), std::numeric_limits<double>::infinity()) -
                     std::max(std::fabs(a), std::fabs(b));
  return std::fabs(a - b) <= 4 * ulp;
}
std::string num(double x) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}

const double nu_vac = 1.0 / axmp::units::mu0;

// A synthetic, generic soft-magnetic table (monotone, convex H(B), differential permeability above mu0 everywhere,
// continued with slope 1/mu0 beyond 3 T): not a material of any vendor.
std::unique_ptr<BHLaw> table_law() {
  return std::make_unique<axmp::TableBH>(std::vector<double>{0.2, 0.5, 1.0, 1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 3.0},
                                         std::vector<double>{60, 120, 220, 450, 900, 2600, 9000, 40000, 150000, 480000});
}
const std::vector<double> kTableKinks = {3.0};  // where dH/dB jumps (the continuation); dH/dB is continuous elsewhere

struct Law {
  std::string name;
  const BHLaw* law;      // nullptr: constant reluctivity nu_lin
  double nu_lin;
  std::vector<double> kinks;  // |B| where dH/dB jumps
};

double norm3(const double v[3]) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
double dot3(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// MFEM's Vector::Norml2 (scaled sum of squares), which the 3D residual, tangent and energy mode 2 pass; the test only
// needs a |B| that differs in its last bits from sqrt(c.c) now and then, to see that each kernel uses what it is given.
double scaled_norm(const double v[3]) {
  double scale = 0.0, sum = 0.0;
  for (int i = 0; i < 3; ++i) {
    if (v[i] == 0.0) continue;
    const double a = std::fabs(v[i]);
    if (scale <= a) {
      const double q = scale / a;
      sum = 1.0 + sum * (q * q);
      scale = a;
    } else {
      const double q = a / scale;
      sum += q * q;
    }
  }
  return scale * std::sqrt(sum);
}

// ------------------------------------------------------------------------------------------- states
struct State3 {
  double c[3];
  double bg[3];
  bool has_bg;
  std::string tag;
};

void random_unit(std::mt19937_64& g, double u[3]) {
  std::normal_distribution<double> n(0.0, 1.0);
  double s = 0;
  do {
    for (int i = 0; i < 3; ++i) u[i] = n(g);
    s = norm3(u);
  } while (s < 1e-3);
  for (int i = 0; i < 3; ++i) u[i] /= s;
}

// States whose total field has the magnitude `bt` (reaction field c = B_tot - B_bg), with a background of magnitude
// `bb` in a random direction, or no background (then c = B_tot).
State3 state_with_total(std::mt19937_64& g, double bt, double bb, bool has_bg, const std::string& tag) {
  State3 s;
  double ut[3], ub[3];
  random_unit(g, ut);
  random_unit(g, ub);
  s.has_bg = has_bg;
  for (int i = 0; i < 3; ++i) {
    s.bg[i] = has_bg ? bb * ub[i] : 0.0;
    s.c[i] = bt * ut[i] - s.bg[i];
  }
  s.tag = tag;
  return s;
}

std::vector<State3> states(const Law& L, std::mt19937_64& g) {
  std::vector<State3> out;
  std::uniform_real_distribution<double> U(0.0, 1.0);
  for (int bgk = 0; bgk < 2; ++bgk) {
    const bool has_bg = bgk == 1;
    for (int k = 0; k < 6; ++k) {
      for (double bt : {0.05, 0.3, 0.9, 1.5, 1.95, 2.05, 2.4, 2.9, 3.2, 4.5})
        out.push_back(state_with_total(g, bt * (1 + 0.01 * U(g)), 0.2 + 2.0 * U(g), has_bg, "regular"));
      for (double bt : {1e-7, 1e-5, 1e-3})
        out.push_back(state_with_total(g, bt, 0.5 + 1.5 * U(g), has_bg, "near zero"));
      for (double kink : L.kinks)
        for (double rel : {-3e-3, -1e-3, 1e-3, 3e-3})
          out.push_back(state_with_total(g, kink * (1 + rel), 0.3 + 1.5 * U(g), has_bg, "close to a kink"));
    }
  }
  // reaction and total field on opposite sides of the knee: B_bg parallel to c
  for (double cb : {0.8, 1.2, 1.9}) {
    State3 s;
    double u[3];
    random_unit(g, u);
    for (int i = 0; i < 3; ++i) {
      s.c[i] = cb * u[i];
      s.bg[i] = 1.37 * u[i];  // |B_tot| off the table's nodes
    }
    s.has_bg = true;
    s.tag = "c below, B_tot above the knee";
    out.push_back(s);
    for (int i = 0; i < 3; ++i) {
      s.c[i] = (2.6 + cb) * u[i];
      s.bg[i] = -cb * u[i] - 0.43 * u[i];
    }
    s.tag = "c above, B_tot below the knee";
    out.push_back(s);
  }
  return out;
}

double dist_to_kink(const Law& L, double b) {
  double d = std::numeric_limits<double>::infinity();
  for (double k : L.kinks) d = std::min(d, std::fabs(b - k));
  return d;
}

// ------------------------------------------------------------------------------------------- 3D form
void flux(const Law& L, const State3& s, const double c[3], double F[3]) {
  mk::flux_3d(L.law, L.nu_lin, c, scaled_norm(c), s.has_bg ? s.bg : nullptr, F);
}
double merit(const Law& L, const State3& s, const double c[3]) {
  return mk::energy_density_3d(L.law, L.nu_lin, c, std::sqrt(dot3(c, c)), dot3(c, c), s.has_bg ? s.bg : nullptr);
}

void test_3d_verbatim(const Law& L, std::mt19937_64& g) {
  // today's expressions (model3d.cpp: NuBCoefficient, NuTensorCoefficient, energy modes 1 and 2), no background
  std::uniform_real_distribution<double> U(-3.0, 3.0);
  for (int k = 0; k < 400; ++k) {
    double c[3] = {U(g), U(g), U(g)};
    if (k % 50 == 0) c[0] = c[1] = c[2] = 0.0;
    if (k % 50 == 1) c[1] = c[2] = 0.0;
    if (k % 50 == 2) {
      c[0] *= 1e-8;
      c[1] *= 1e-8;
      c[2] *= 1e-8;
    }
    // the |B| of the call site: Norml2, sqrt(c.c), or one ulp off either, to see that the kernel uses what it is given
    double norms[3] = {scaled_norm(c), std::sqrt(dot3(c, c)), 0};
    norms[2] = std::nextafter(norms[0], 10.0);
    for (double cn : norms) {
      const std::string at = L.name + " c=(" + num(c[0]) + "," + num(c[1]) + "," + num(c[2]) + ") |B|=" + num(cn);
      // residual: V *= law ? law->nu(|V|) : nu_attr
      double F[3];
      mk::flux_3d(L.law, L.nu_lin, c, cn, nullptr, F);
      const double nu = L.law ? L.law->nu(cn) : L.nu_lin;
      for (int i = 0; i < 3; ++i) check(same(F[i], c[i] * nu), "3D flux, no background, is c * nu(|B| passed): " + at);
      // the output may alias the input (the engine scales V in place)
      double V[3] = {c[0], c[1], c[2]};
      mk::flux_3d(L.law, L.nu_lin, V, cn, nullptr, V);
      for (int i = 0; i < 3; ++i) check(same(V[i], F[i]), "3D flux in place: " + at);
      // tangent and secant
      for (bool secant : {false, true}) {
        double K[3][3], R[3][3];
        mk::tangent_3d(L.law, L.nu_lin, c, cn, nullptr, secant, K);
        for (auto& row : R)
          for (double& x : row) x = 0.0;
        if (!L.law) {
          for (int i = 0; i < 3; ++i) R[i][i] = L.nu_lin;
        } else {
          for (int i = 0; i < 3; ++i) R[i][i] = L.law->nu(cn);
          if (!secant) {
            const double d2 = 2.0 * L.law->dnu_dB2(cn);
            for (int i = 0; i < 3; ++i)
              for (int j = 0; j < 3; ++j) R[i][j] += d2 * c[i] * c[j];
          }
        }
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j)
            check(same(K[i][j], R[i][j]),
                  std::string(secant ? "3D secant" : "3D tangent") + " (" + std::to_string(i) + "," + std::to_string(j) +
                      "), no background, is today's expression: " + at + " got " + num(K[i][j]) + " want " + num(R[i][j]));
      }
      check(same(mk::secant_nu_3d(L.law, L.nu_lin, c, cn, nullptr), L.law ? L.law->nu(cn) : L.nu_lin),
            "3D secant reluctivity, no background: " + at);
      // energy mode 1: law->energy(sqrt(B2)) or 0.5 nu B2, with the caller's B2 (one ulp off c.c here)
      const double c2 = std::nextafter(dot3(c, c), 10.0);
      const double w = mk::energy_density_3d(L.law, L.nu_lin, c, cn, c2, nullptr);
      check(same(w, L.law ? L.law->energy(cn) : 0.5 * L.nu_lin * c2), "3D energy density, no background: " + at);
    }
  }
}

void test_3d_derivatives(const Law& L, std::mt19937_64& g) {
  std::vector<State3> S = states(L, g);
  int n_bg = 0, n_nobg = 0;
  for (const State3& s : S) {
    const double* bg = s.has_bg ? s.bg : nullptr;
    double Bt[3];
    for (int i = 0; i < 3; ++i) Bt[i] = s.c[i] + (s.has_bg ? s.bg[i] : 0.0);
    const double bt = norm3(Bt), bb = s.has_bg ? norm3(s.bg) : 0.0;
    const double dk = dist_to_kink(L, bt);
    // step: small against |B_tot| and against the distance to a kink; not so small that round-off of the merit
    // (of size w(B_bg)) dominates
    double h = bt < 1e-2 ? 1e-5 : 1e-6 * std::max(bt, 1.0);
    h = std::min(h, 0.05 * dk);
    if (bt < 1e-2 && dk < 1e-2) h = 1e-6;
    const std::string at = L.name + " [" + s.tag + "] |B_tot|=" + num(bt) + " |B_bg|=" + num(bb) +
                           (s.has_bg ? " with background" : " without background");
    (s.has_bg ? n_bg : n_nobg)++;
    double F[3];
    flux(L, s, s.c, F);
    const double nu_t = L.law ? L.law->nu(bt) : L.nu_lin;
    const double Hscale = nu_t * bt + nu_vac * bb + (L.law ? L.law->nu0() : L.nu_lin) * 1e-3;
    // residual = gradient of the merit density
    for (int k = 0; k < 4; ++k) {
      double d[3];
      if (k < 3) {
        d[0] = d[1] = d[2] = 0;
        d[k] = 1;
      } else {
        random_unit(g, d);
      }
      double cp[3], cm[3];
      for (int i = 0; i < 3; ++i) {
        cp[i] = s.c[i] + h * d[i];
        cm[i] = s.c[i] - h * d[i];
      }
      const double fd = (merit(L, s, cp) - merit(L, s, cm)) / (2 * h);
      const double an = dot3(F, d);
      const double wscale = std::fabs(merit(L, s, s.c)) + (L.law ? L.law->energy(bt) : 0.5 * nu_t * bt * bt) +
                            (L.law ? L.law->energy(bb) : 0.5 * nu_t * bb * bb) + nu_vac * bb * bt;
      const double tol = 1e-6 * Hscale + 8e-16 * wscale / h;
      check(std::fabs(fd - an) <= tol, "3D residual is the derivative of the merit: " + at + " direction " +
                                           std::to_string(k) + ": fd " + num(fd) + " F.d " + num(an));
    }
    // tangent = Jacobian of the residual
    double K[3][3];
    mk::tangent_3d(L.law, L.nu_lin, s.c, scaled_norm(s.c), bg, false, K);
    double Kmax = 0;
    for (auto& row : K)
      for (double x : row) Kmax = std::max(Kmax, std::fabs(x));
    for (int j = 0; j < 3; ++j) {
      double cp[3] = {s.c[0], s.c[1], s.c[2]}, cm[3] = {s.c[0], s.c[1], s.c[2]};
      cp[j] += h;
      cm[j] -= h;
      double Fp[3], Fm[3];
      flux(L, s, cp, Fp);
      flux(L, s, cm, Fm);
      for (int i = 0; i < 3; ++i) {
        const double fd = (Fp[i] - Fm[i]) / (2 * h);
        // near zero the table law's |B|-dependence is not smooth at the scale of the step (nu = nu0 + a |B| + ...):
        // central differences carry an error of order a h there
        const double tol = (bt < 1e-2 ? 1e-4 : 2e-6) * Kmax + 8e-16 * Hscale / h;
        check(std::fabs(fd - K[i][j]) <= tol, "3D tangent is the Jacobian of the residual: " + at + " (" +
                                                  std::to_string(i) + "," + std::to_string(j) + "): fd " + num(fd) +
                                                  " K " + num(K[i][j]));
      }
    }
    // symmetric, and positive definite for a monotone law
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < i; ++j)
        check(std::fabs(K[i][j] - K[j][i]) <= 1e-14 * Kmax, "3D tangent is symmetric: " + at);
    double dd[3];
    random_unit(g, dd);
    double q = 0;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) q += dd[i] * K[i][j] * dd[j];
    check(q > 0, "3D tangent is positive definite: " + at);
  }
  check(n_bg > 50 && n_nobg > 50, L.name + ": states with and without a background were generated");
}

void test_3d_background_closed_form(const Law& L, std::mt19937_64& g) {
  std::uniform_real_distribution<double> U(-2.0, 2.0);
  for (int k = 0; k < 300; ++k) {
    double c[3] = {U(g), U(g), U(g)}, bg[3] = {U(g), U(g), U(g)};
    if (k % 30 == 0) c[0] = c[1] = c[2] = 0.0;  // c = 0: F = H(B_bg) - nu_vac B_bg exactly
    if (k % 30 == 1)
      for (int i = 0; i < 3; ++i) c[i] = -bg[i] * (1 + 1e-9);  // B_tot near zero
    double Bt[3];
    for (int i = 0; i < 3; ++i) Bt[i] = bg[i] + c[i];
    const double bt = norm3(Bt), bb = norm3(bg);
    const std::string at = L.name + " c=(" + num(c[0]) + "," + num(c[1]) + "," + num(c[2]) + ") B_bg=(" + num(bg[0]) +
                           "," + num(bg[1]) + "," + num(bg[2]) + ")";
    const double nu_t = L.law ? L.law->nu(bt) : L.nu_lin;
    // F = H(B_tot) - nu_vac B_bg, H(B) = nu(|B|) B (the law's own H(|B|) direction B/|B|)
    double F[3];
    mk::flux_3d(L.law, L.nu_lin, c, scaled_norm(c), bg, F);
    const double scale = nu_t * bt + nu_vac * bb + 1e-300;
    for (int i = 0; i < 3; ++i) {
      const double want = nu_t * Bt[i] - nu_vac * bg[i];
      check(std::fabs(F[i] - want) <= 1e-14 * scale,
            "3D flux with a background is H(B_bg + c) - nu_vac B_bg: " + at + " got " + num(F[i]) + " want " + num(want));
    }
    if (L.law && bt > 1e-6) {  // against the law's H(|B|), not nu(|B|): H(B_tot) along B_tot
      for (int i = 0; i < 3; ++i) {
        const double want = L.law->H(bt) * Bt[i] / bt - nu_vac * bg[i];
        check(std::fabs(F[i] - want) <= 1e-12 * scale, "3D flux with a background against the law's H: " + at);
      }
    }
    // the cancellation: with the vacuum reluctivity the background leaves only nu_vac c
    if (!L.law) {
      double Fv[3];
      mk::flux_3d(nullptr, nu_vac, c, scaled_norm(c), bg, Fv);
      for (int i = 0; i < 3; ++i)
        check(std::fabs(Fv[i] - nu_vac * c[i]) <= 4e-16 * nu_vac * (bb + norm3(c)),
              "3D flux with a background and the vacuum reluctivity is nu_vac c: " + at);
    }
    // the law, its tangent and its secant are evaluated at the total field: the background branch at c equals the
    // branch without a background at B_tot (whose |B| is the background branch's sqrt(B_tot.B_tot))
    for (bool secant : {false, true}) {
      double K1[3][3], K2[3][3];
      mk::tangent_3d(L.law, L.nu_lin, c, scaled_norm(c), bg, secant, K1);
      mk::tangent_3d(L.law, L.nu_lin, Bt, mk::norm3(Bt), nullptr, secant, K2);
      double kmax = 0;
      for (auto& row : K2)
        for (double x : row) kmax = std::max(kmax, std::fabs(x));
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          check(std::fabs(K1[i][j] - K2[i][j]) <= 1e-14 * kmax,
                std::string(secant ? "3D secant" : "3D tangent") + " with a background is evaluated at B_tot: " + at);
    }
    check(std::fabs(mk::secant_nu_3d(L.law, L.nu_lin, c, scaled_norm(c), bg) - nu_t) <= 1e-15 * nu_t,
          "3D secant reluctivity with a background is nu(|B_tot|): " + at);
    // merit: w(B_tot) - w(B_bg) - nu_vac B_bg . c; zero at c = 0
    const double w = mk::energy_density_3d(L.law, L.nu_lin, c, std::sqrt(dot3(c, c)), dot3(c, c), bg);
    const double want = L.law ? L.law->energy(bt) - L.law->energy(bb) - nu_vac * dot3(bg, c)
                              : 0.5 * L.nu_lin * dot3(c, c) + (L.nu_lin - nu_vac) * dot3(bg, c);
    const double wscale = (L.law ? L.law->energy(bt) + L.law->energy(bb) : 0.5 * L.nu_lin * (bt * bt + bb * bb)) +
                          nu_vac * bb * norm3(c) + 1e-300;
    check(std::fabs(w - want) <= 1e-13 * wscale, "3D merit density with a background: " + at + " got " + num(w) +
                                                     " want " + num(want));
    if (k % 30 == 0) check(w == 0.0, "3D merit density with a background is 0 at c = 0: " + at);
  }
}

// ------------------------------------------------------------------------------------------- 2D form
void test_2d_verbatim(const Law& L, std::mt19937_64& g) {
  // today's assembly (axi_poloidal.cpp, PoloidalProblem::assemble_at), no background
  std::uniform_real_distribution<double> U(-3.0, 3.0), V(-50.0, 50.0);
  for (int k = 0; k < 400; ++k) {
    double Br = U(g), Bz = U(g);
    if (k % 40 == 0) Br = Bz = 0.0;
    if (k % 40 == 1) Br *= 1e-8, Bz *= 1e-8;
    const double B = std::sqrt(Br * Br + Bz * Bz);
    for (double Bn : {B, std::nextafter(B, 10.0)}) {  // the |B| passed is the one used
      const mk::Point2D p = mk::point_2d(L.law, L.nu_lin, Br, Bz, Bn, nullptr);
      const std::string at = L.name + " B=(" + num(Br) + "," + num(Bz) + ") |B|=" + num(Bn);
      double nu, dnu = 0, wdens;
      if (L.law) {
        nu = L.law->nu(Bn);
        dnu = L.law->dnu_dB2(Bn);
        wdens = L.law->energy(Bn);
      } else {
        nu = L.nu_lin;
        wdens = 0.5 * nu * Bn * Bn;
      }
      check(same(p.nu, nu) && same(p.dnu, dnu) && same(p.w, wdens), "2D scalars, no background: " + at);
      check(same(p.Br, Br) && same(p.Bz, Bz), "2D point keeps B[u] without a background: " + at);
      check(p.sr == 0.0 && p.sz == 0.0 && !p.bg, "2D point has no subtracted term without a background: " + at);
      // projections on basis curls b_i = (br_i, bz_i)
      for (int m = 0; m < 6; ++m) {
        const double bri = V(g), bzi = V(g), brj = V(g), bzj = V(g);
        const double bi = Br * bri + Bz * bzi, bj = Br * brj + Bz * bzj;
        check(same(mk::proj_2d(p, bri, bzi), bi), "2D projection B.b_i: " + at);
        check(same(mk::residual_2d(p, bri, bzi), nu * bi), "2D residual projection is nu * (B . b_i): " + at);
        check(same(mk::tangent_2d(p, bri, bzi, brj, bzj), nu * (bri * brj + bzi * bzj) + 2.0 * dnu * bi * bj),
              "2D tangent projection is nu (b_i.b_j) + 2 dnu (B.b_i)(B.b_j): " + at);
      }
    }
  }
}

void test_2d_derivatives_and_closed_form(const Law& L, std::mt19937_64& g) {
  std::vector<State3> S = states(L, g);
  for (const State3& s3 : S) {
    // the meridional plane: (r, z) = components 0 and 2 of the 3D state
    const double Br = s3.c[0], Bz = s3.c[2];
    double bgv[2] = {s3.bg[0], s3.bg[2]};
    const double* bg = s3.has_bg ? bgv : nullptr;
    const double Btr = Br + (bg ? bgv[0] : 0.0), Btz = Bz + (bg ? bgv[1] : 0.0);
    const double bt = std::sqrt(Btr * Btr + Btz * Btz), bb = bg ? std::sqrt(bgv[0] * bgv[0] + bgv[1] * bgv[1]) : 0.0;
    const double dk = dist_to_kink(L, bt);
    double h = bt < 1e-2 ? 1e-5 : 1e-6 * std::max(bt, 1.0);
    h = std::min(h, 0.05 * dk);
    if (bt < 1e-2 && dk < 1e-2) h = 1e-6;
    const std::string at = L.name + " [" + s3.tag + "] 2D |B_tot|=" + num(bt) + (bg ? " with background" : "");
    auto P = [&](double r, double z) { return mk::point_2d(L.law, L.nu_lin, r, z, std::sqrt(r * r + z * z), bg); };
    const mk::Point2D p = P(Br, Bz);
    const double nu_t = L.law ? L.law->nu(bt) : L.nu_lin;
    const double Hscale = nu_t * bt + nu_vac * bb + (L.law ? L.law->nu0() : L.nu_lin) * 1e-3;
    const double wscale = std::fabs(p.w) + (L.law ? L.law->energy(bt) + L.law->energy(bb) : nu_t * (bt * bt + bb * bb)) +
                          nu_vac * bb * bt;
    double dirs[3][2] = {{1, 0}, {0, 1}, {0.6, -0.8}};
    for (auto& d : dirs) {
      const double fd = (P(Br + h * d[0], Bz + h * d[1]).w - P(Br - h * d[0], Bz - h * d[1]).w) / (2 * h);
      const double an = mk::residual_2d(p, d[0], d[1]);
      check(std::fabs(fd - an) <= 1e-6 * Hscale + 8e-16 * wscale / h,
            "2D residual projection is the derivative of the merit: " + at + ": fd " + num(fd) + " r " + num(an));
    }
    double Kmax = std::fabs(p.nu) + 2 * std::fabs(p.dnu) * bt * bt;
    for (auto& dj : dirs)
      for (auto& di : dirs) {
        const double fd = (mk::residual_2d(P(Br + h * dj[0], Bz + h * dj[1]), di[0], di[1]) -
                           mk::residual_2d(P(Br - h * dj[0], Bz - h * dj[1]), di[0], di[1])) /
                          (2 * h);
        const double an = mk::tangent_2d(p, di[0], di[1], dj[0], dj[1]);
        const double tol = (bt < 1e-2 ? 1e-4 : 2e-6) * Kmax + 8e-16 * Hscale / h;
        check(std::fabs(fd - an) <= tol, "2D tangent projection is the derivative of the residual: " + at + ": fd " +
                                             num(fd) + " K " + num(an));
      }
    if (!bg) continue;
    // closed form of the background branch
    check(p.bg, "2D point records the background: " + at);
    check(std::fabs(p.Br - Btr) <= 1e-15 * bt + 1e-300 && std::fabs(p.Bz - Btz) <= 1e-15 * bt + 1e-300,
          "2D point carries B_tot: " + at);
    check(std::fabs(p.nu - nu_t) <= 1e-15 * nu_t, "2D reluctivity at |B_tot|: " + at);
    if (L.law)
      check(std::fabs(p.dnu - L.law->dnu_dB2(bt)) <= 1e-12 * std::fabs(L.law->dnu_dB2(bt)) + 1e-300,
            "2D dnu/dB^2 at |B_tot|: " + at);
    check(std::fabs(p.sr - nu_vac * bgv[0]) <= 1e-15 * nu_vac * bb && std::fabs(p.sz - nu_vac * bgv[1]) <= 1e-15 * nu_vac * bb,
          "2D subtracted term is nu_vac B_bg: " + at);
    const double wwant = L.law ? L.law->energy(bt) - L.law->energy(bb) - nu_vac * (bgv[0] * Br + bgv[1] * Bz)
                               : 0.5 * L.nu_lin * (Br * Br + Bz * Bz) + (L.nu_lin - nu_vac) * (bgv[0] * Br + bgv[1] * Bz);
    check(std::fabs(p.w - wwant) <= 1e-13 * wscale, "2D merit density with a background: " + at);
    const double rwant = nu_t * (Btr * 0.6 - Btz * 0.8) - nu_vac * (bgv[0] * 0.6 - bgv[1] * 0.8);
    check(std::fabs(mk::residual_2d(p, 0.6, -0.8) - rwant) <= 1e-14 * Hscale,
          "2D residual projection with a background is (H(B_tot) - nu_vac B_bg) . b: " + at);
    // F at c = 0 and the merit there
    const mk::Point2D p0 = P(0.0, 0.0);
    const double nub = L.law ? L.law->nu(bb) : L.nu_lin;
    const double r0 = mk::residual_2d(p0, 0.6, -0.8), r0want = (nub - nu_vac) * (bgv[0] * 0.6 - bgv[1] * 0.8);
    check(std::fabs(r0 - r0want) <= 1e-14 * (nub + nu_vac) * bb, "2D residual at B[u] = 0 is (nu(B_bg) - nu_vac) B_bg . b: " +
                                                                    at + " got " + num(r0) + " want " + num(r0want));
    check(p0.w == 0.0, "2D merit density is 0 at B[u] = 0: " + at);
  }
}

void test_forms_agree(const Law& L, std::mt19937_64& g) {
  // the 2D projections against the 3D vector form with c = (Br, 0, Bz), b = (br, 0, bz)
  std::uniform_real_distribution<double> U(-2.5, 2.5);
  for (int k = 0; k < 200; ++k) {
    const double Br = U(g), Bz = U(g), bgr = U(g), bgz = U(g), br = U(g), bz = U(g), br2 = U(g), bz2 = U(g);
    for (bool with_bg : {false, true}) {
      double c[3] = {Br, 0.0, Bz}, bg3[3] = {bgr, 0.0, bgz}, bg2[2] = {bgr, bgz};
      const double cn = std::sqrt(Br * Br + Bz * Bz);
      const mk::Point2D p = mk::point_2d(L.law, L.nu_lin, Br, Bz, cn, with_bg ? bg2 : nullptr);
      double F[3], K[3][3];
      mk::flux_3d(L.law, L.nu_lin, c, cn, with_bg ? bg3 : nullptr, F);
      mk::tangent_3d(L.law, L.nu_lin, c, cn, with_bg ? bg3 : nullptr, false, K);
      const double b1[3] = {br, 0, bz}, b2[3] = {br2, 0, bz2};
      const double r3 = dot3(F, b1);
      double t3 = 0;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) t3 += b1[i] * K[i][j] * b2[j];
      const double sc = (std::fabs(p.nu) * 6 + nu_vac * 3) * (std::fabs(br) + std::fabs(bz)) * (1 + std::fabs(br2) + std::fabs(bz2)) *
                        (1 + std::fabs(p.dnu) * 40 / std::max(std::fabs(p.nu), 1e-300));
      const std::string at = L.name + (with_bg ? " with background" : " without background");
      check(std::fabs(mk::residual_2d(p, br, bz) - r3) <= 1e-14 * sc, "2D residual equals the 3D flux dotted with b: " + at);
      check(std::fabs(mk::tangent_2d(p, br, bz, br2, bz2) - t3) <= 1e-13 * sc, "2D tangent equals b_i . K b_j of the 3D form: " + at);
      check(std::fabs(p.w - mk::energy_density_3d(L.law, L.nu_lin, c, cn, Br * Br + Bz * Bz, with_bg ? bg3 : nullptr)) <=
                1e-13 * (std::fabs(p.w) + (L.law ? L.law->energy(cn + 6) : p.nu * 50)),
            "2D merit density equals the 3D one: " + at);
    }
  }
}

}  // namespace

int main() {
  check(std::fabs(mk::kNuVac - 1.0 / axmp::units::mu0) == 0.0, "kNuVac is 1/mu0");
  axmp::KneeBH knee(1000.0, 2.0);
  std::unique_ptr<BHLaw> table = table_law();
  std::vector<Law> laws = {{"knee(mu_r=1000, B_sat=2 T)", &knee, 0.0, {2.0}},
                           {"table", table.get(), 0.0, kTableKinks},
                           {"linear(mu_r=300)", nullptr, nu_vac / 300.0, {}},
                           {"linear(vacuum)", nullptr, nu_vac, {}}};
  std::mt19937_64 g(0x5eed1234u);
  for (const Law& L : laws) {
    test_3d_verbatim(L, g);
    test_3d_derivatives(L, g);
    test_3d_background_closed_form(L, g);
    test_2d_verbatim(L, g);
    test_2d_derivatives_and_closed_form(L, g);
    test_forms_agree(L, g);
  }
  std::printf("magnetic kernels: %d checks, %d failed (%s comparison of today's expressions)\n", checks, failures,
              kBitwise ? "bit-for-bit" : "4-ulp");
  return failures == 0 ? 0 : 1;
}
