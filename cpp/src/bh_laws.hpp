// The object-form B-H laws beyond the table: the analytic families (Langevin, Brillouin, tanh, Froehlich-Kennelly,
// arctangent), Brauer's and Marrocco's laws, the smooth knee and the object knee, expression laws, temperature families
// and effective curves for time-harmonic use. Internal: not installed. The parser (spec.cpp) validates the keys of a
// law and hands the accepted, numeric document to `build`, which constructs the law once; `make_bh` then returns a
// delegating view of that one object, so every consumer sees the same bits.
#pragma once

#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/spec.hpp"
#include "axionmultiphysics/units.hpp"

namespace axmp::bhlaws {

using json = nlohmann::json;

inline constexpr double kEps = 2.220446049250313e-16;
inline const double kNuVac = 1.0 / units::mu0;
inline const double kInf = std::numeric_limits<double>::infinity();
inline const double kNaN = std::numeric_limits<double>::quiet_NaN();

// The construction time (s) above which a law's parse carries the warning law.construction_slow.
inline constexpr double kConstructionBudgetSeconds = 10.0;

// Constructs the law of c (c.kind is not "table"), or returns the one built before from the same inputs (a bounded process-wide cache). Throws the coded errors of the law's own checks (an expression that
// is not finite, an effective curve that is not admissible, ...) and appends the parse-time warnings (law.continued)
// to `warnings`. The members of a temperature or effective law are taken from c.members: those of an analytic kind
// carry their own built law, a table member is built here.
std::shared_ptr<const BHLaw> build(const spec::BHCurve& c, std::vector<Error>& warnings);

// A thin BHLaw that delegates every call to a law built once.
std::unique_ptr<BHLaw> view(std::shared_ptr<const BHLaw> law);

// The supremum of J = B - mu0 H(B) of a law (the saturation polarization, T): the report's value for the object laws, the
// continuation's for a table, the closed form of the legacy knee.
double J_saturation_T(const BHLaw& law);

// The same from a law's report, with where it comes from ("parameter", "cut", "continuation", "closed_form", "given",
// "fitted", "mixture"; "unknown" with NaN when the report says nothing). The one lookup of the report, the scene and the
// views of the composite laws.
std::pair<double, std::string> saturation_polarization(const LawReport& report);

// The scalar law of a spec curve: its own built law for the analytic kinds, a fresh one otherwise.
std::shared_ptr<const BHLaw> law_of(const spec::BHCurve& c);

// Safeguarded Newton inversion of an increasing function (the evaluation of a law given as B(H), and the cuts):
// solves f(x) = target on [lo, hi] from x0, to the stop |f - target| <= 4 eps |target| or a bracket of 4 ulp. At most
// 100 steps; never throws; a NaN target gives NaN.
template <class F, class D>
double invert(const F& f, const D& df, double target, double lo, double hi, double x0) {
  if (!(target == target)) return kNaN;
  double x = std::min(std::max(x0, lo), hi);
  for (int it = 0; it < 100; ++it) {
    const double r = f(x) - target;
    if (r > 0) hi = x;
    else lo = x;
    if (std::fabs(r) <= 4 * kEps * std::fabs(target) || hi - lo <= 4 * kEps * hi) break;
    double xn = x - r / df(x);
    if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
    x = xn;
  }
  return x;
}

// The common part of every object law built here.
class ObjectLaw : public BHLaw {
 public:
  LawRange range() const noexcept override {
    LawRange r;
    r.B_max_T = Bmax_;
    return r;
  }
  LawReport report() const override;
  double J_saturation() const { return Jsat_; }
  std::string kind_;
  json details_;
  double Jsat_ = 0.0;
  double Bmax_ = kInf;
  double construction_s_ = -1.0;  // seconds the construction took, when it was timed (effective curves); never in the report
};

// The saturation blend of a law that ends at (Be, He) with slope ge: dH/dB rises linearly to 1/mu0 over [Be, Be + L],
// then stays there. we is the energy at Be. J() is the polarization of the blend's end.
struct Blend {
  double Be = kInf, He = 0, ge = 0, we = 0, L = 0;
  void eval(double B, double& H, double& g, double& w) const {
    if (B <= Be + L) {
      const double d = B - Be;
      H = He + ge * d + (kNuVac - ge) * d * d / (2 * L);
      g = ge + (kNuVac - ge) * d / L;
      w = we + He * d + ge * d * d / 2 + (kNuVac - ge) * d * d * d / (6 * L);
      return;
    }
    const double H1 = He + (ge + kNuVac) * L / 2, w1 = we + He * L + ge * L * L / 2 + (kNuVac - ge) * L * L / 6,
                 d = B - (Be + L);
    H = H1 + kNuVac * d;
    g = kNuVac;
    w = w1 + H1 * d + kNuVac * d * d / 2;
  }
  double J() const { return Be + L - units::mu0 * (He + (ge + kNuVac) * L / 2); }
};

// The parse-time pieces of the composite kinds (bh_laws_composite.cpp).
std::shared_ptr<const BHLaw> build_temperature(const spec::BHCurve& c);
std::shared_ptr<const BHLaw> build_effective(const spec::BHCurve& c);

// The material's name in a JSON pointer "/materials/<name>/...", or "".
std::string material_of(const std::string& where);

// A law whose H, dH/dB and energy at one B share one inversion (the laws given in H, the temperature mixtures): want is a
// mask of 1 (H), 2 (dH/dB), 4 (w); the parts not asked for are left alone.
class SharedInversion {
 public:
  virtual ~SharedInversion() = default;
  virtual void hgw(double B, unsigned want, double& H, double& g, double& w) const = 0;
};

// A law that is closed-form in H: B(H), dB/dH and the co-energy int_0^H B dh (the members of a temperature family and
// the base of an effective curve use it where it exists).
class HDrivenView {
 public:
  virtual ~HDrivenView() = default;
  virtual double Bh(double h) const = 0;
  virtual double dBh(double h) const = 0;
  virtual double co(double h) const = 0;
};

}  // namespace axmp::bhlaws
