// The small-signal (incremental) magnetic response of an object-form B-H law about its static state: the models of
// bh.small_signal (docs/design_format.md) in the quasi-static pickup problems of both static engines. Internal: not
// installed. One expression per model, shared by each engine's pickup operator, the energy form of L_p and the
// surface-loss weights, so that the three use the same operator.
//
// An isotropic law H = nu(|B|) B linearized about the static field B0 (e = B0/|B0|) gives dH = K dB with the tangent
//   K = nu_s (I - e e^T) + nu_d e e^T = nu I + 2 (dnu/dB^2) B0 B0^T,   nu_s = H/B, nu_d = dH/dB at |B0|,
// the differential reluctivity along the static field and the secant one across it (Bozorth, Ferromagnetism, 1951,
// ch. 18). It is the static Newton tangent, so the small signal of the discrete problem is the derivative of its static
// solution with respect to the sources ("differential", the default of an object law). "secant" is nu_s I.
// "reversible" takes measured relative permeabilities along (mu_p) and across (mu_t) the static field:
//   K = nu_t (I - e e^T) + nu_p e e^T,   nu = 1 / (mu0 mu_r).
// The quasi-static problems read the real part of the lowest-frequency row of each table, piecewise linear in |B0|
// and constant beyond the first and last columns. An isotropic material has no direction at zero bias, so the parser
// requires the two tables to agree there (to 1e-6), and the tensor is continuous in B0: at |B0| = 0 it is nu_t I, which
// is then nu_p I as well.
//
// The full-wave (RF) problems of both engines read the complex value of each table at the sweep frequency: the PCHIP
// interpolant in ln f of the real and of the imaginary part, linear in |B0| between columns, constant beyond the last
// column (the parser refuses a sweep outside the rows). The reluctivity tensor nu = nu_t (I - e e^T) + nu_p e e^T is
// then complex (Im mu >= 0: a passive, lossy material) and depends on the frequency (fullwave_nu_*).
//
// Legacy string laws ("bh": "knee" | "table") are not handled here: every consumer keeps its own (secant) expression.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <memory>
#include <string>

#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/spec.hpp"
#include "axionmultiphysics/units.hpp"
#include "magnetic_kernels.hpp"
#include "model_errors.hpp"

namespace axmp::small_signal {

enum class Model { secant, differential, reversible };

// A material whose small-signal response follows bh.small_signal: kind soft_magnetic with an object-form law.
inline bool object_law(const spec::Material& m) { return m.kind == spec::MaterialKind::Iron && m.bh.object; }

inline Model model_of(const spec::Material& m) {
  const std::string& s = m.bh.small_signal_model;
  return s == "secant" ? Model::secant : s == "reversible" ? Model::reversible : Model::differential;
}

// The relative permeability of a reversible table in the quasi-static limit: the real part of the lowest-frequency row
// at the static |B|, linear between columns, constant beyond them.
inline double reversible_mu_r(const spec::PermeabilityTable& t, double B) {
  const std::vector<double>& x = t.B_T;
  const std::vector<double>& y = t.re.front();
  if (x.size() == 1 || !(B > x.front())) return y.front();  // a non-finite B takes the first column
  if (B >= x.back()) return y.back();
  const size_t k = static_cast<size_t>(std::upper_bound(x.begin(), x.end(), B) - x.begin());  // x[k-1] <= B < x[k]
  const double s = (B - x[k - 1]) / (x[k] - x[k - 1]);
  return y[k - 1] + s * (y[k] - y[k - 1]);
}

// The reluctivities of reversible data along (nu_p) and across (nu_t) a static field of magnitude B.
inline void reversible_nu(const spec::BHCurve& c, double B, double& nu_p, double& nu_t) {
  nu_p = 1.0 / (units::mu0 * reversible_mu_r(c.mu_r_parallel, B));
  nu_t = 1.0 / (units::mu0 * reversible_mu_r(c.mu_r_transverse, B));
}

// ---------------------------------------------------------------------------------------------- full wave
// The value and the slope at t of the monotone piecewise-cubic Hermite interpolant (PCHIP; Fritsch and Carlson, SIAM J.
// Numer. Anal. 17, 238 (1980), with the slopes of Fritsch and Butland, SIAM J. Sci. Stat. Comput. 5, 300 (1984), and the
// shape-preserving three-point end slopes, as scipy's PchipInterpolator) of the data y(i) at the increasing nodes
// x[i], held constant beyond the first and last node. On each interval it is monotone between its two data, so it
// keeps the sign of data that have one (Im mu >= 0) and does not overshoot. dy: its derivative in t (0 beyond the
// nodes).
template <class Y>
double pchip(const std::vector<double>& x, const Y& y, double t, double* dy = nullptr) {
  const size_t n = x.size();
  if (dy) *dy = 0.0;
  if (n == 1 || !(t >= x.front())) return y(0);  // a non-finite t takes the first node
  if (t > x.back()) return y(n - 1);
  // x[k] <= t < x[k+1], or the last interval at t = x[n-1] (its one-sided slope there)
  const size_t k = t >= x.back() ? n - 2 : static_cast<size_t>(std::upper_bound(x.begin(), x.end(), t) - x.begin()) - 1;
  auto h = [&](size_t i) { return x[i + 1] - x[i]; };
  auto delta = [&](size_t i) { return (y(i + 1) - y(i)) / h(i); };
  auto sgn = [](double v) { return (v > 0.0) - (v < 0.0); };
  auto slope = [&](size_t i) -> double {
    if (n == 2) return delta(0);
    if (i == 0 || i == n - 1) {  // one-sided three-point slope, shape preserving
      const size_t a = i == 0 ? 0 : n - 2, b = i == 0 ? 1 : n - 3;  // the end interval and its neighbour
      const double d = ((2.0 * h(a) + h(b)) * delta(a) - h(a) * delta(b)) / (h(a) + h(b));
      if (sgn(d) != sgn(delta(a))) return 0.0;
      if (sgn(delta(a)) != sgn(delta(b)) && std::fabs(d) > 3.0 * std::fabs(delta(a))) return 3.0 * delta(a);
      return d;
    }
    const double d0 = delta(i - 1), d1 = delta(i);
    if (sgn(d0) != sgn(d1) || d0 == 0.0 || d1 == 0.0) return 0.0;
    const double w1 = 2.0 * h(i) + h(i - 1), w2 = h(i) + 2.0 * h(i - 1);
    return (w1 + w2) / (w1 / d0 + w2 / d1);
  };
  const double hk = h(k), s = (t - x[k]) / hk, s2 = s * s, s3 = s2 * s;
  const double y0 = y(k), y1 = y(k + 1), m0 = slope(k), m1 = slope(k + 1);
  if (dy) *dy = ((6.0 * s2 - 6.0 * s) * (y0 - y1) / hk + (3.0 * s2 - 4.0 * s + 1.0) * m0 + (3.0 * s2 - 2.0 * s) * m1);
  return (2.0 * s3 - 3.0 * s2 + 1.0) * y0 + (s3 - 2.0 * s2 + s) * hk * m0 + (-2.0 * s3 + 3.0 * s2) * y1 +
         (s3 - s2) * hk * m1;
}

// The complex relative permeability of a reversible table at frequency f (Hz) and static |B| (T): on each of the two
// columns around B the PCHIP interpolant (pchip) of the real and of the imaginary part in ln f, then linear in |B|
// between the columns; constant beyond the first and last columns and rows (a non-finite B takes the first column).
// dmu_df (optional): its derivative in f, continuous in f within the rows. smooth (optional): false beyond the rows
// (where the held value has no derivative that continues the data's; the parser refuses a sweep there).
inline std::complex<double> reversible_mu_c(const spec::PermeabilityTable& t, double f, double B,
                                            std::complex<double>* dmu_df = nullptr, bool* smooth = nullptr) {
  using cplx = std::complex<double>;
  const std::vector<double>& xb = t.B_T;
  size_t jb = 0;
  double wb = 0.0;
  if (xb.size() > 1 && B > xb.front()) {
    if (!(B < xb.back())) {
      jb = xb.size() - 2;
      wb = 1.0;
    } else {
      jb = static_cast<size_t>(std::upper_bound(xb.begin(), xb.end(), B) - xb.begin()) - 1;  // xb[jb] <= B < xb[jb+1]
      wb = (B - xb[jb]) / (xb[jb + 1] - xb[jb]);
    }
  }
  std::vector<double> lnf(t.f_Hz.size());
  for (size_t i = 0; i < lnf.size(); ++i) lnf[i] = std::log(t.f_Hz[i]);
  // within the parser's relative 1e-9 of the first or last row: that row, with its one-sided slope
  const double tf = std::clamp(std::log(f), f >= t.f_Hz.front() * (1 - 1e-9) ? lnf.front() : -HUGE_VAL,
                               f <= t.f_Hz.back() * (1 + 1e-9) ? lnf.back() : HUGE_VAL);
  auto column = [&](size_t j, cplx& d) {  // PCHIP in ln f of column j: value and d/d(ln f)
    double dre = 0.0, dim = 0.0;
    const double re = pchip(lnf, [&](size_t i) { return t.re[i][j]; }, tf, &dre);
    const double im = pchip(lnf, [&](size_t i) { return t.im[i][j]; }, tf, &dim);
    d = cplx(dre, dim);
    return cplx(re, im);
  };
  cplx d0 = 0.0, d1 = 0.0;
  cplx v = column(jb, d0);
  if (xb.size() > 1 && wb > 0.0) {
    const cplx v1 = column(jb + 1, d1);
    v += wb * (v1 - v);
    d0 += wb * (d1 - d0);
  }
  if (dmu_df) *dmu_df = d0 / f;  // d/df = d/d(ln f) / f
  if (smooth) *smooth = f >= t.f_Hz.front() * (1 - 1e-9) && f <= t.f_Hz.back() * (1 + 1e-9);
  return v;
}

// The full-wave reluctivities along (nu_p) and across (nu_t) a static field of magnitude B at frequency f, and their
// derivatives in the angular frequency omega = 2 pi f (dnu_*, optional; *smooth as for reversible_mu_c, both tables).
struct FullwaveNu {
  std::complex<double> nu_p, nu_t, dnu_p = 0.0, dnu_t = 0.0;
  bool smooth = true;
};
inline FullwaveNu fullwave_nu(const spec::BHCurve& c, double f, double B) {
  using cplx = std::complex<double>;
  FullwaveNu out;
  cplx dp = 0.0, dt = 0.0;
  bool sp = true, st = true;
  const cplx mp = reversible_mu_c(c.mu_r_parallel, f, B, &dp, &sp);
  const cplx mt = reversible_mu_c(c.mu_r_transverse, f, B, &dt, &st);
  out.nu_p = 1.0 / (units::mu0 * mp);
  out.nu_t = 1.0 / (units::mu0 * mt);
  // d(1/(mu0 mu))/d omega = -(dmu/df) / (2 pi mu0 mu^2)
  out.dnu_p = -dp / (2.0 * units::pi * units::mu0 * mp * mp);
  out.dnu_t = -dt / (2.0 * units::pi * units::mu0 * mt * mt);
  out.smooth = sp && st;
  return out;
}

// The complex full-wave reluctivity tensor of reversible data at the static field B (3 components, the total field) and
// frequency f, row-major (nu = nu_t I + (nu_p - nu_t) e e^T, e = B/|B|; isotropic at |B| = 0, where the parser makes the
// two tables agree); dK (optional) its derivative in omega.
inline FullwaveNu fullwave_tensor_3d(const spec::BHCurve& c, double f, const double B[3], std::complex<double> K[9],
                                     std::complex<double>* dK = nullptr) {
  const double b = std::sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
  const FullwaveNu n = fullwave_nu(c, f, b);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      const double ee = b > 0.0 ? B[i] * B[j] / (b * b) : 0.0;
      K[3 * i + j] = (i == j ? n.nu_t : 0.0) + (n.nu_p - n.nu_t) * ee;
      if (dK) dK[3 * i + j] = (i == j ? n.dnu_t : 0.0) + (n.dnu_p - n.dnu_t) * ee;
    }
  return n;
}

// The same in the meridional plane of the axisymmetric engine for a poloidal RF field over a poloidal static field
// (Br, Bz): {K_rr, K_rz, K_zz}.
inline void fullwave_tensor_2d(const spec::BHCurve& c, double f, double Br, double Bz, std::complex<double> K[3]) {
  const double b = std::sqrt(Br * Br + Bz * Bz);
  const FullwaveNu n = fullwave_nu(c, f, b);
  const std::complex<double> d = b > 0.0 ? (n.nu_p - n.nu_t) / (b * b) : std::complex<double>(0.0);
  K[0] = n.nu_t + d * Br * Br;
  K[1] = d * Br * Bz;
  K[2] = n.nu_t + d * Bz * Bz;
}

// The complex full-wave permeability (H/m) of reversible data for an RF field along (`along`) or across a static field
// of magnitude B, at frequency f.
inline std::complex<double> fullwave_mu(const spec::BHCurve& c, double f, double B, bool along) {
  return units::mu0 * reversible_mu_c(along ? c.mu_r_parallel : c.mu_r_transverse, f, B);
}

// A table whose rows differ (its values depend on the frequency).
inline bool reversible_dispersive(const spec::PermeabilityTable& t) {
  for (size_t k = 1; k < t.f_Hz.size(); ++k)
    if (t.re[k] != t.re[0] || t.im[k] != t.im[0]) return true;
  return false;
}

// Whether the full-wave reluctivity of reversible data has a derivative in the frequency at f that continues the data:
// within the rows of every table that depends on the frequency (PCHIP is continuously differentiable there; beyond
// the rows the data are held).
inline bool reversible_smooth_at(const spec::BHCurve& c, double f) {
  for (const spec::PermeabilityTable* t : {&c.mu_r_parallel, &c.mu_r_transverse}) {
    if (!reversible_dispersive(*t)) continue;
    bool smooth = true;
    reversible_mu_c(*t, f, 0.0, nullptr, &smooth);
    if (!smooth) return false;
  }
  return true;
}

// Reversible data with a magnetic loss somewhere (an imaginary part > 0 in either table).
inline bool reversible_lossy(const spec::BHCurve& c) {
  for (const spec::PermeabilityTable* t : {&c.mu_r_parallel, &c.mu_r_transverse})
    for (const auto& row : t->im)
      for (double v : row)
        if (v > 0.0) return true;
  return false;
}

// The largest |mu_r| of a material's reversible data at frequency f over all columns (the mesh's wavelength and skin
// checks).
inline double fullwave_max_abs_mu_r(const spec::BHCurve& c, double f) {
  double m = 0.0;
  for (const spec::PermeabilityTable* t : {&c.mu_r_parallel, &c.mu_r_transverse})
    for (double B : t->B_T) m = std::max(m, std::abs(reversible_mu_c(*t, f, B)));
  return m;
}

// A full-wave sweep through the object law of the material m named by a mesh's boundary group (which the parser does not
// read): its reversible data must cover every swept frequency, as the parser requires of a region's material
// (law.reversible_data_required). det: the details (material, group); swept: the frequencies (an adaptive band's ends).
inline void require_reversible_data(const spec::Material& m, const std::vector<double>& swept, nlohmann::json det) {
  const spec::BHCurve& c = m.bh;
  const std::string where = "/materials/" + m.name + "/bh";
  det["model"] = c.small_signal_model;
  if (c.small_signal_model != "reversible")
    throw axmp::model::msg::reversible_data_required(m.name, c.small_signal_model, {}, det, where);
  const double lo = std::max(c.mu_r_parallel.f_Hz.front(), c.mu_r_transverse.f_Hz.front());
  const double hi = std::min(c.mu_r_parallel.f_Hz.back(), c.mu_r_transverse.f_Hz.back());
  std::vector<double> uncovered;
  for (double f : swept)
    if (f < lo * (1 - 1e-9) || f > hi * (1 + 1e-9)) uncovered.push_back(f);
  if (uncovered.empty()) return;
  det["rows_f_min_Hz"] = lo;
  det["rows_f_max_Hz"] = hi;
  det["uncovered_f_Hz"] = uncovered;
  throw axmp::model::msg::reversible_data_required(m.name, c.small_signal_model, uncovered, det,
                                                   where + "/small_signal");
}

// The small-signal reluctivity tensor of an object law at the static field, in the arguments of the 3D kernels
// (magnetic_kernels.hpp): c = curl A of the static solution, cnorm = |c| as the caller computes it, Bbg = the background
// at the point or nullptr; the static field is c (no background) or B_bg + c. "differential" and "secant" are the
// kernels' tangent and secant, operation for operation.
inline void tensor_3d(const spec::Material& m, const BHLaw& law, const double c[3], double cnorm, const double* Bbg,
                      double K[3][3]) {
  const Model model = model_of(m);
  if (model != Model::reversible) {
    magnetic::tangent_3d(&law, 0.0, c, cnorm, Bbg, model == Model::secant, K);
    return;
  }
  double B[3] = {c[0], c[1], c[2]};
  double b = cnorm;
  if (Bbg) {
    for (int i = 0; i < 3; ++i) B[i] += Bbg[i];
    b = magnetic::norm3(B);
  }
  double nu_p, nu_t;
  reversible_nu(m.bh, b, nu_p, nu_t);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) K[i][j] = 0.0;
  const double d = b > 0.0 ? (nu_p - nu_t) / (b * b) : 0.0;  // b = 0: nu_p = nu_t (the parser's check)
  for (int i = 0; i < 3; ++i) {
    K[i][i] = nu_t;
    for (int j = 0; j < 3; ++j) K[i][j] += d * B[i] * B[j];
  }
}

// The same tensor in the meridional plane of the axisymmetric engine, for a poloidal small signal over a poloidal static
// field (Br, Bz) (the total field): {K_rr, K_rz, K_zz}.
inline void tensor_2d(const spec::Material& m, const BHLaw& law, double Br, double Bz, double K[3]) {
  const double b = std::sqrt(Br * Br + Bz * Bz);
  double nu_a, d;  // K = nu_a I + d B B^T
  switch (model_of(m)) {
    case Model::secant:
      nu_a = law.nu(b);
      d = 0.0;
      break;
    case Model::differential:
      nu_a = law.nu(b);
      d = 2.0 * law.dnu_dB2(b);
      break;
    default: {
      double nu_p, nu_t;
      reversible_nu(m.bh, b, nu_p, nu_t);
      nu_a = nu_t;
      d = b > 0.0 ? (nu_p - nu_t) / (b * b) : 0.0;  // b = 0: nu_p = nu_t (the parser's check)
    }
  }
  K[0] = nu_a + d * Br * Br;
  K[1] = d * Br * Bz;
  K[2] = nu_a + d * Bz * Bz;
}

// The small-signal permeability (H/m) of an object law for a signal parallel (`along`) or transverse to a static field
// of magnitude B (the axisymmetric engine's toroidal signals over a toroidal or a poloidal static field): along it the
// differential dB/dH, across it the secant B/H (1/nu0 at B = 0); reversible data along or across.
inline double mu_scalar(const spec::Material& m, const BHLaw& law, double B, bool along) {
  const Model model = model_of(m);
  if (model == Model::reversible) {
    double nu_p, nu_t;
    reversible_nu(m.bh, B, nu_p, nu_t);
    return 1.0 / (along ? nu_p : nu_t);
  }
  if (along && model == Model::differential) return 1.0 / law.dHdB(B);
  return B > 0.0 ? 1.0 / law.nu(B) : 1.0 / law.nu0();
}

// The saturation polarization of an object law (T), from its report: J_saturation_T where the report gives it (the
// analytic, expression, temperature and effective kinds), else the polarization held beyond the data ("saturation") or
// mu0 Ms of "approach_to_saturation" (a table); 0 when the report gives none.
inline double saturation_polarization_T(const spec::Material& m) {
  const nlohmann::json& s = m.bh.summary;
  if (!s.is_object()) return 0.0;
  if (s.contains("J_saturation_T") && s.at("J_saturation_T").is_number()) {
    const double J = s.at("J_saturation_T").get<double>();
    if (std::isfinite(J) && J > 0.0) return J;
  }
  if (!s.contains("continuation") || !s.at("continuation").is_object()) return 0.0;
  const nlohmann::json& c = s.at("continuation");
  if (c.contains("J_continued_T") && c.at("J_continued_T").is_number()) return c.at("J_continued_T").get<double>();
  if (c.contains("Ms_A_m") && c.at("Ms_A_m").is_number()) return units::mu0 * c.at("Ms_A_m").get<double>();
  return 0.0;
}

// The law report's spread of the differential permeability (two interpolants of a table), 0 where it gives none.
inline double differential_spread(const spec::Material& m) {
  const nlohmann::json& s = m.bh.summary;
  if (!s.is_object() || !s.contains("mu_r_differential_spread") || !s.at("mu_r_differential_spread").is_number()) return 0.0;
  return s.at("mu_r_differential_spread").get<double>();
}

// The static bias above which the slope of a "normal" or "initial" curve is no longer the small-signal permeability
// (the finding law.small_signal_unmodelled): 1 % of the saturation polarization, else 1 % of the law's largest B of data.
// A law with neither (no saturation polarization, no finite data end) gets 0: any static bias counts, and the warning
// fires (the conservative side: the law says nothing about where its slope stops being the small-signal one).
inline double significant_bias_T(const spec::Material& m) {
  const double J = saturation_polarization_T(m);
  if (J > 0.0) return 0.01 * J;
  return std::isfinite(m.bh.data_end_T) && m.bh.data_end_T > 0.0 ? 0.01 * m.bh.data_end_T : 0.0;
}

// The slope test of a "normal" or "initial" curve (law.small_signal_unmodelled, with the bias threshold above): the
// relative permeabilities of the law's slope at zero field (its initial permeability, the reversible one there) and at
// the largest static bias. The finding fires when they differ by more than slope_change_limit, whatever the bias: in the
// Rayleigh region the slope mu_i + 2 eta H leaves the initial permeability well below 1 % of the saturation
// polarization when mu_i is small (iron with mu_i 200 and eta 25 m/A: a slope five times mu_i at 0.012 T). A value
// that is not finite and positive is reported as 0 and does not fire.
inline constexpr double slope_change_limit = 0.05;
struct SlopeAtBias {
  double mu_r_initial = 0.0;       // 1 / (mu0 dH/dB) at B = 0
  double mu_r_differential = 0.0;  // 1 / (mu0 dH/dB) at the largest static bias
  bool known() const { return mu_r_initial > 0.0 && mu_r_differential > 0.0; }
  double change() const { return known() ? std::fabs(mu_r_differential / mu_r_initial - 1.0) : 0.0; }
};
inline SlopeAtBias slope_at_bias(const BHLaw& law, double max_bias_T) {
  auto mu_r = [](double dHdB) { return std::isfinite(dHdB) && dHdB > 0.0 ? 1.0 / (units::mu0 * dHdB) : 0.0; };
  SlopeAtBias s;
  s.mu_r_initial = mu_r(law.dHdB(0.0));
  s.mu_r_differential = mu_r(law.dHdB(max_bias_T));
  if (!std::isfinite(s.mu_r_initial) || !std::isfinite(s.mu_r_differential)) s = SlopeAtBias{};
  return s;
}

// The curve kind of an object law: its own `curve`; for a temperature family the members' common one ("" when they
// differ: `kinds` lists them); for an effective curve "effective".
inline std::string curve_kind(const spec::Material& m, std::string& kinds) {
  kinds.clear();
  if (m.bh.kind == "effective") return "effective";
  if (m.bh.kind == "temperature" && !m.bh.members.empty()) {
    const std::string first = m.bh.members.front().curve;
    bool same = true;
    for (const spec::BHCurve& c : m.bh.members) {
      if (kinds.find("\"" + c.curve + "\"") == std::string::npos) kinds += (kinds.empty() ? "\"" : ", \"") + c.curve + "\"";
      same = same && c.curve == first;
    }
    return same ? first : "";
  }
  return m.bh.curve;
}

// Why the small-signal permeability of an object law is not modelled by its data (law.small_signal_unmodelled), or ""
// when it is (reversible data, or a normal or initial curve at a small bias): "curve" for an "anhysteretic" or "unknown"
// curve, at any bias; "biased" for a "normal" or "initial" curve under a significant static bias (max_bias_T above
// significant_bias_T, or a slope there that differs from the initial permeability by more than slope_change_limit:
// `slope`, the caller's slope_at_bias), whose slope there is an upper bound on the reversible permeability; "effective"
// for an effective (amplitude) curve, whose slope is not a small-signal permeability; "mixed" for a temperature family
// whose members' curves differ.
inline std::string unmodelled_reason(const spec::Material& m, double max_bias_T, const SlopeAtBias& slope) {
  if (model_of(m) == Model::reversible) return "";
  std::string kinds;
  const std::string c = curve_kind(m, kinds);
  if (c == "effective") return "effective";
  if (c.empty()) return "mixed";
  if (c == "unknown" || c == "anhysteretic") return "curve";
  if ((c == "normal" || c == "initial") &&
      (max_bias_T > significant_bias_T(m) || slope.change() > slope_change_limit))
    return "biased";
  return "";
}

// The findings of a pickup solve through the object law of material `name` (regions `regions`, largest static |B|
// `max_bias_T`), and the report entries of its reversible data (`report`: pickup.small_signal.<name>):
// law.small_signal_unmodelled (unmodelled_reason), and for reversible data the frequency of the row read, its largest
// |im/re|, and law.reversible_data_limits when that row is lossy (|im/re| > 0.1) or the bias exceeds the last column.
inline std::vector<spec::EmFinding> findings(const spec::Material& m, const std::string& name,
                                             const std::vector<std::string>& regions, double max_bias_T,
                                             nlohmann::json& report) {
  namespace msg = axmp::model::msg;
  std::vector<spec::EmFinding> out;
  auto add = [&](Error e) {
    spec::EmFinding f;
    f.kind = spec::EmFinding::Kind::warning;
    f.error = std::move(e);
    out.push_back(std::move(f));
  };
  const std::string where = "/materials/" + name + "/bh";
  std::string kinds;
  const std::string curve = curve_kind(m, kinds);
  // the slope test needs the law itself (a view or a table: cheap), for the curves it applies to only
  SlopeAtBias slope;
  if (model_of(m) != Model::reversible && (curve == "normal" || curve == "initial")) {
    // the material's law as the engines hold it (a plug-in: the loaded law)
    const std::shared_ptr<const MagneticLaw> law = make_law(m.bh);
    if (const BHLaw* iso = law->isotropic()) slope = slope_at_bias(*iso, max_bias_T);
  }
  const std::string why = unmodelled_reason(m, max_bias_T, slope);
  if (!why.empty()) {
    nlohmann::json det = {{"material", name}, {"curve", curve.empty() ? kinds : curve}, {"model", m.bh.small_signal_model},
                          {"regions", regions}, {"max_bias_T", max_bias_T}, {"reason", why}};
    if (why == "biased") {
      const bool above = max_bias_T > significant_bias_T(m), turned = slope.change() > slope_change_limit;
      det["bias_threshold_T"] = significant_bias_T(m);
      det["mu_r_initial"] = slope.mu_r_initial;
      det["mu_r_differential_at_max_bias"] = slope.mu_r_differential;
      det["slope_change"] = slope.change();
      det["slope_change_limit"] = slope_change_limit;
      det["criteria"] = nlohmann::json::array();
      if (above) det["criteria"].push_back("bias_above_threshold");
      if (turned) det["criteria"].push_back("slope_change");
      det["upper_bound"] = true;
    }
    add(msg::small_signal_unmodelled(name, curve.empty() ? kinds : curve, m.bh.small_signal_model, why, max_bias_T, det,
                                     where));
  }
  if (model_of(m) != Model::reversible) return out;
  const spec::PermeabilityTable& p = m.bh.mu_r_parallel;
  const spec::PermeabilityTable& t = m.bh.mu_r_transverse;
  double loss = 0.0;
  for (const spec::PermeabilityTable* x : {&p, &t})
    for (size_t k = 0; k < x->re.front().size(); ++k) loss = std::max(loss, std::fabs(x->im.front()[k] / x->re.front()[k]));
  const double last = std::min(p.B_T.back(), t.B_T.back());
  report["f_Hz_read"] = {{"mu_r_parallel", p.f_Hz.front()}, {"mu_r_transverse", t.f_Hz.front()}};
  report["max_im_over_re"] = loss;
  report["B_last_column_T"] = last;
  const nlohmann::json base = {{"material", name}, {"f_Hz_read", report["f_Hz_read"]}};
  if (loss > 0.1) {
    nlohmann::json det = base;
    det.update({{"reason", "lossy_row"}, {"max_im_over_re", loss}, {"limit", 0.1}});
    add(msg::reversible_data_limits(name, "the row read by the quasi-static problems (the lowest frequency) has |im/re| up "
                                          "to " + msg::jnum(loss) + ", above 0.1: its loss is not small, and these "
                                          "problems take its real part only", det, where + "/small_signal"));
  }
  if (max_bias_T > last) {
    nlohmann::json det = base;
    det.update({{"reason", "beyond_columns"}, {"max_bias_T", max_bias_T}, {"B_last_column_T", last}});
    add(msg::reversible_data_limits(name, "the static |B| reaches " + msg::jnum(max_bias_T) + " T, beyond the tables' last "
                                          "column (" + msg::jnum(last) + " T), whose values are held beyond it",
                                    det, where + "/small_signal"));
  }
  return out;
}

}  // namespace axmp::small_signal
