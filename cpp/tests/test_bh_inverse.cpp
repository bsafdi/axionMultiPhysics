// BHLaw::B_of_H, the inverse law B(H) that the static toroidal field's secant iteration and its RF closures evaluate:
//   1. every built-in law (the legacy knee and table, the object table, the analytic families, a cut and continued
//      Brauer law, an expression law, a temperature family and an effective curve): the same bits as the inverse as it
//      was before laws that are not finite were handled (a verbatim copy below), at fields from 1e-3 A/m to 1e9 A/m, and
//      H(B_of_H(h)) = h to the iteration's stop;
//   2. a law that is not finite beyond a field (NaN H, dH/dB and w beyond 150 T): the solution below it is found (the
//      first bracket of the iteration lies beyond it for h >= 2.4e5 A/m), against the closed form of the saturated knee
//      to 1e-12; NaN where the solution lies beyond it (before: a finite B whose H is NaN, 628 T for a root of 2.45 T);
//   3. a law constant beyond a field (H never reaches h): NaN, in bounded time (before: the bracket doubled for ever;
//      ctest's timeout ends a hang);
//   4. a law with a band where it is not finite: a solution below the band is found; inside it NaN; beyond it, the result
//      is that solution or NaN, never a finite B whose H is not h;
//   5. h <= 0 gives 0; a NaN or infinite h gives NaN.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/spec.hpp"
#include "axionmultiphysics/units.hpp"

using axmp::BHLaw;
using json = nlohmann::json;

namespace {

int failures = 0;
long checks = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    if (failures < 60) std::printf("FAIL: %s\n", what.c_str());
    std::fflush(stdout);
    ++failures;
  }
}
std::uint64_t bits(double x) {
  std::uint64_t u;
  std::memcpy(&u, &x, sizeof u);
  return u;
}
std::string num(double x) {
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}
const double mu0 = axmp::units::mu0;
const double kNaN = std::numeric_limits<double>::quiet_NaN();

// BHLaw::B_of_H as it was before non-finite laws were handled (materials.cpp), verbatim on the law's own H and dHdB
double frozen_B_of_H(const BHLaw& L, double h) {
  if (h <= 0) return 0.0;
  double lo = 0, hi = std::max(h / L.dHdB(0.0), 1e-9);
  while (L.H(hi) < h) {
    lo = hi;
    hi *= 2;
  }
  double B = 0.5 * (lo + hi);
  for (int it = 0; it < 200; ++it) {
    const double f = L.H(B) - h;
    if (f > 0) hi = B;
    else lo = B;
    if (std::fabs(f) <= 1e-13 * h || hi - lo <= 1e-15 * hi) break;
    double Bn = B - f / L.dHdB(B);
    B = (Bn > lo && Bn < hi) ? Bn : 0.5 * (lo + hi);
  }
  return B;
}

json design_with(const json& material) {
  json region = {{"name", "core"}, {"shape", {{"rect", {{"r", {0.0, 0.1}}, {"z", {0.0, 0.1}}}}}}, {"material", "m"}};
  return {{"schema", "axionmultiphysics.design/1"}, {"name", "bh_inverse"}, {"materials", {{"m", material}}},
          {"regions", json::array({region})}};
}

// the law of a design whose material "m" is `material` (kind iron)
std::shared_ptr<const BHLaw> law_of(const json& material) {
  const axmp::spec::Design d = axmp::spec::parse_design(design_with(material));
  return std::shared_ptr<const BHLaw>(axmp::make_bh(d.materials.at("m").bh));
}

// the knee (mu_r 500, B_sat 1.2 T) with a planted defect beyond a field: NaN, or H constant, or NaN on a band
class Masked final : public BHLaw {
 public:
  enum class Kind { nan_beyond, flat_beyond, nan_band };
  Masked(Kind k, double from, double to = 0.0) : k_(k), from_(from), to_(to), knee_(500.0, 1.2) {}
  double H(double B) const override {
    if (masked(B)) return k_ == Kind::flat_beyond ? knee_.H(from_) : kNaN;
    return knee_.H(B);
  }
  double dHdB(double B) const override {
    if (masked(B)) return k_ == Kind::flat_beyond ? 0.0 : kNaN;
    return knee_.dHdB(B);
  }
  double energy(double B) const override {
    if (masked(B)) return k_ == Kind::flat_beyond ? knee_.energy(from_) + knee_.H(from_) * (B - from_) : kNaN;
    return knee_.energy(B);
  }
  axmp::LawRange range() const noexcept override { return axmp::LawRange{}; }
  axmp::LawReport report() const override { return knee_.report(); }

 private:
  bool masked(double B) const { return k_ == Kind::nan_band ? (B >= from_ && B <= to_) : B > from_; }
  Kind k_;
  double from_, to_;
  axmp::KneeBH knee_;
};

// the closed form of the knee's inverse (mu_r 500, B_sat 1.2 T)
double knee_inverse(double h) {
  const double Hs = 1.2 / (mu0 * 500.0);
  return h <= Hs ? mu0 * 500.0 * h : 1.2 + mu0 * (h - Hs);
}

}  // namespace

int main() {
  // ------------------------------------------------------------------ 1. built-in laws keep their bits
  const json tanh = {{"law", "tanh"}, {"Js_T", 1.8}, {"mu_r_initial", 5000.0}};
  json tanh77 = tanh;
  tanh77["T_K"] = 77.0;
  std::vector<double> H_rows = {0.0}, B_rows = {0.0};
  for (int k = 0; k < 19; ++k) {
    const double h = std::pow(10.0, k * 6.0 / 18.0), Ms = 2.0 / mu0, a = Ms / (1e4 - 1.0);
    H_rows.push_back(h);
    B_rows.push_back(mu0 * (h + Ms * h / (a + h)));
  }
  const std::vector<std::pair<std::string, json>> materials = {
      {"legacy knee", {{"kind", "iron"}, {"bh", "knee"}, {"mu_r", 1000.0}, {"B_sat", 1.5}}},
      {"legacy table", {{"kind", "iron"}, {"bh", "table"}, {"B", {0.0, 0.5, 1.2, 1.6, 1.9}}, {"H", {0.0, 80.0, 400.0, 3000.0, 30000.0}}}},
      {"object table", {{"kind", "iron"}, {"bh", {{"law", "table"}, {"H_A_m", H_rows}, {"B_T", B_rows}}}}},
      {"object table, approach to saturation",
       {{"kind", "iron"}, {"bh", {{"law", "table"}, {"H_A_m", H_rows}, {"B_T", B_rows}, {"out_of_range", "approach_to_saturation"}}}}},
      {"langevin", {{"kind", "iron"}, {"bh", {{"law", "langevin"}, {"Js_T", 1.6}, {"mu_r_initial", 5000.0}}}}},
      {"tanh", {{"kind", "iron"}, {"bh", tanh}}},
      {"froehlich_kennelly", {{"kind", "iron"}, {"bh", {{"law", "froehlich_kennelly"}, {"Js_T", 2.0}, {"mu_r_initial", 1e4}}}}},
      {"brauer (cut and continued)", {{"kind", "iron"}, {"bh", {{"law", "brauer"}, {"k1_m_H", 30.0}, {"k2_1_T2", 2.0}, {"k3_m_H", 120.0}}}}},
      {"smooth knee", {{"kind", "iron"}, {"bh", {{"law", "smooth_knee"}, {"mu_r", 1000.0}, {"B_sat_T", 1.6}}}}},
      {"expression",
       {{"kind", "iron"},
        {"bh", {{"law", "expression"}, {"of", {"B_mag"}}, {"gives", "nu_m_H"}, {"expr", "k1*exp(k2*B_mag^2) + k3"},
                {"parameters", {{"k1", 30.0}, {"k2", 2.0}, {"k3", 120.0}}}, {"range", {{"B_mag", {0, 2.2}}}}}}}},
      {"temperature",
       {{"kind", "iron"},
        {"bh", {{"law", "temperature"}, {"at_T_K", 150.0},
                {"curves", {tanh77,
                            {{"law", "langevin"}, {"T_K", 293.0}, {"Js_T", 1.5}, {"mu_r_initial", 3000.0}}}}}}}},
      {"effective",
       {{"kind", "iron"},
        {"bh", {{"law", "effective"}, {"method", "first_harmonic"}, {"sinusoidal", "H"}, {"of_law", tanh},
                {"range", {{"B_mag", {0, 3.0}}}}}}}}};
  for (const auto& [label, material] : materials) {
    std::shared_ptr<const BHLaw> law;
    try {
      law = law_of(material);
    } catch (const std::exception& e) {
      check(false, label + ": the law builds (" + e.what() + ")");
      continue;
    }
    long same = 0, n = 0;
    double worst = 0.0;
    for (int k = 0; k <= 240; ++k) {
      const double h = std::pow(10.0, -3.0 + 12.0 * k / 240.0);
      const double b = law->B_of_H(h), ref = frozen_B_of_H(*law, h);
      ++n;
      if (bits(b) == bits(ref)) ++same;
      else check(false, label + ": B_of_H(" + num(h) + ") = " + num(b) + ", the inverse as it was: " + num(ref));
      worst = std::max(worst, std::fabs(law->H(b) - h) / h);
    }
    check(same == n, label + ": the bits of the inverse as it was at " + std::to_string(same) + " of " + std::to_string(n) +
                         " fields");
    // the iteration stops at |H - h| <= 1e-13 h or a bracket of 1e-15 B: H at the bracket's width, dH/dB B 1e-15 / h
    check(worst <= 1e-9, label + ": H(B_of_H(h)) = h to " + num(worst));
  }

  // ------------------------------------------------------------------ 2. not finite beyond 150 T
  {
    const Masked law(Masked::Kind::nan_beyond, 150.0);
    for (double h : {1e3, 1e4, 1e5, 2.4e5, 1e6, 1e7, 5e7, 1e8, 1.1e8}) {
      const double b = law.B_of_H(h), want = knee_inverse(h);
      check(std::fabs(b - want) <= 1e-12 * want && std::isfinite(law.H(b)),
            "NaN beyond 150 T: B_of_H(" + num(h) + ") = " + num(b) + ", the closed form " + num(want));
    }
    for (double h : {1e3, 1e4, 1e5})  // brackets that stay below 150 T: the inverse as it was, bit for bit
      check(bits(law.B_of_H(h)) == bits(frozen_B_of_H(law, h)), "NaN beyond 150 T: the bits below it at " + num(h));
    for (double h : {1.2e8, 1e9, 1e12})  // solutions beyond 150 T (B = 1.2 T + mu0 (h - Hs))
      check(std::isnan(law.B_of_H(h)), "NaN beyond 150 T: B_of_H(" + num(h) + ") = " + num(law.B_of_H(h)) + ", not NaN");
    // what the inverse as it was returned there: a finite B whose H is NaN
    const double old = frozen_B_of_H(law, 1e6);
    check(std::isfinite(old) && std::isnan(law.H(old)) && std::fabs(old - knee_inverse(1e6)) > 100.0,
          "the inverse as it was: B_of_H(1e6) = " + num(old) + " (H there NaN), the closed form " + num(knee_inverse(1e6)));
  }
  // ------------------------------------------------------------------ 3. constant beyond 150 T
  {
    const Masked law(Masked::Kind::flat_beyond, 150.0);
    const auto t0 = std::chrono::steady_clock::now();
    for (double h : {1.2e8, 1e10, 1e300}) {
      const double b = law.B_of_H(h);
      check(std::isnan(b), "constant beyond 150 T: B_of_H(" + num(h) + ") = " + num(b) + ", not NaN");
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(s < 1.0, "constant beyond 150 T: three inverses in " + num(s) + " s");
    const double b = law.B_of_H(1e8), want = knee_inverse(1e8);
    check(std::fabs(b - want) <= 1e-12 * want, "constant beyond 150 T: B_of_H(1e8) = " + num(b) + ", the closed form " + num(want));
  }
  // ------------------------------------------------------------------ 4. a band where the law is not finite
  {
    const Masked law(Masked::Kind::nan_band, 2.9, 3.1);
    for (double h : {1e3, 1e5, 1e6, 1.2e6}) {  // solutions below 2.9 T
      const double b = law.B_of_H(h), want = knee_inverse(h);
      check(std::fabs(b - want) <= 1e-12 * want, "NaN on [2.9, 3.1] T: B_of_H(" + num(h) + ") = " + num(b) + ", the closed form " +
                                                      num(want));
    }
    // the solution inside the band (H of the knee at 3.0 T): no finite B has H(B) = h; the iteration ends at the band's
    // edge without converging, and the result is NaN, not that edge (a finite B whose H is not h)
    {
      const double h = axmp::KneeBH(500.0, 1.2).H(3.0);
      const double b = law.B_of_H(h);
      check(std::isnan(b), "NaN on [2.9, 3.1] T: B_of_H(H(3.0 T) = " + num(h) + ") = " + num(b) + ", not NaN");
    }
    for (double h : {2e6, 1e7, 1e8}) {  // solutions beyond 3.1 T: found, or NaN, never a finite B whose H is not h
      const double b = law.B_of_H(h);
      check(std::isnan(b) || std::fabs(law.H(b) - h) <= 1e-12 * h,
            "NaN on [2.9, 3.1] T: B_of_H(" + num(h) + ") = " + num(b) + " is the solution or NaN");
    }
  }
  // ------------------------------------------------------------------ 5. h itself
  {
    const axmp::KneeBH knee(1000.0, 1.5);
    check(knee.B_of_H(0.0) == 0.0 && knee.B_of_H(-5.0) == 0.0, "h <= 0: B = 0");
    check(std::isnan(knee.B_of_H(kNaN)) && std::isnan(knee.B_of_H(std::numeric_limits<double>::infinity())),
          "h NaN or infinite: NaN");
  }
  std::printf("%ld checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
