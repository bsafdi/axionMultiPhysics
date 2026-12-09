// Saturation statistics of the regions with a nonlinear B-H law at a converged (or final) static state: one pass over
// the quadrature points of the residual, at the total field (the background included). Internal: not installed.
// Shared by the axisymmetric and the 3D engines; the 3D engine reduces the partial sums over the ranks (pack/unpack).
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/units.hpp"

namespace axmp::newton {

struct LawRegionStats {
  // sums (volume-weighted), then maxima, then minima: the order of pack()
  double volume = 0, B_volume = 0, saturated_volume = 0, beyond_volume = 0, extrapolated = 0;
  double not_finite = 0;  // the points where the law (H or dH/dB) is not finite (a law_not_finite state)
  double B_max = 0, H_max = 0, secant_max = -std::numeric_limits<double>::infinity(),
         differential_max = -std::numeric_limits<double>::infinity();
  double secant_min = std::numeric_limits<double>::infinity(), differential_min = std::numeric_limits<double>::infinity();
  double mu_r_initial = 0;

  // one quadrature point: |B_tot| = b, its volume dV (of revolution in 2D)
  void add(const BHLaw& law, double b, double dV) {
    const double mu0 = units::mu0;
    const double mu_i = 1.0 / (mu0 * law.nu0());
    mu_r_initial = mu_i;
    const double H = law.H(b);
    const double dHdB = law.dHdB(b);
    volume += dV;
    B_volume += b * dV;
    if (b > law.range().B_max_T) {
      beyond_volume += dV;
      extrapolated += 1.0;
    }
    B_max = std::max(B_max, b);
    // a point where the law is not finite: the law's values of the region (H, the permeabilities, the saturated
    // fraction) are not defined, and are written null (to_json)
    if (!std::isfinite(H) || !std::isfinite(dHdB)) {
      not_finite += 1.0;
      return;
    }
    const double secant = b > 0 && H > 0 ? b / (mu0 * H) : mu_i;
    const double differential = 1.0 / (mu0 * dHdB);
    // saturated: the differential susceptibility below a tenth of the initial one, (mu_d - 1) < (mu_i - 1) / 10 (the
    // same as mu_d < mu_i / 10 for mu_i >> 1, and meaningful for a weakly magnetic law, whose mu_d never falls below 1)
    if (differential - 1.0 < (mu_i - 1.0) / 10.0) saturated_volume += dV;
    H_max = std::max(H_max, std::fabs(H));
    secant_max = std::max(secant_max, secant);
    secant_min = std::min(secant_min, secant);
    differential_max = std::max(differential_max, differential);
    differential_min = std::min(differential_min, differential);
  }
  static constexpr int kSums = 6, kMax = 4, kMin = 2;
  void pack(double* sums, double* maxs, double* mins) const {
    const double s[kSums] = {volume, B_volume, saturated_volume, beyond_volume, extrapolated, not_finite};
    const double x[kMax] = {B_max, H_max, secant_max, differential_max};
    const double n[kMin] = {secant_min, differential_min};
    std::copy(s, s + kSums, sums);
    std::copy(x, x + kMax, maxs);
    std::copy(n, n + kMin, mins);
  }
  void unpack(const double* sums, const double* maxs, const double* mins) {
    volume = sums[0], B_volume = sums[1], saturated_volume = sums[2], beyond_volume = sums[3], extrapolated = sums[4];
    not_finite = sums[5];
    B_max = maxs[0], H_max = maxs[1], secant_max = maxs[2], differential_max = maxs[3];
    secant_min = mins[0], differential_min = mins[1];
  }
  nlohmann::json to_json() const {
    const double v = std::max(volume, 1e-300);
    // the law's values: null where the law is not finite at some point of the region
    auto law_value = [this](double x) { return not_finite > 0 ? nlohmann::json(nullptr) : nlohmann::json(x); };
    nlohmann::json out = {{"volume_m3", volume},
                          {"mu_r_initial", mu_r_initial},
                          {"B_max_T", B_max},
                          {"B_mean_T", B_volume / v},
                          {"H_max_A_m", law_value(H_max)},
                          {"mu_r_secant_min", law_value(secant_min)},
                          {"mu_r_secant_max", law_value(secant_max)},
                          {"mu_r_differential_min", law_value(differential_min)},
                          {"mu_r_differential_max", law_value(differential_max)},
                          {"saturated_fraction", law_value(saturated_volume / v)},
                          {"beyond_data_fraction", beyond_volume / v},
                          {"extrapolated_points", static_cast<long>(std::llround(extrapolated))}};
    if (not_finite > 0) out["law_not_finite_points"] = static_cast<long>(std::llround(not_finite));
    return out;
  }
};

}  // namespace axmp::newton
