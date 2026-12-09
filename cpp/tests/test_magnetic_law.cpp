// The vector constitutive-law interface MagneticLaw (materials.hpp) and the B-H laws as its isotropic subclasses:
//   1. the interface: BHLaw is a MagneticLaw; the scalar API (H, dHdB, energy, nu, dnu_dB2, nu0, B_of_H), make_bh
//      and the constructors keep their signatures, and the kernels of the static engines still take a const BHLaw*,
//      so the engines compile against it unchanged; eval never throws (noexcept); the point and the context are
//      plain structs with the stated defaults; a law that is not isotropic, and a new isotropic law, are written by
//      overriding exactly the members named here;
//   2. the scalar API of the knee and table laws gives today's bits, against a frozen copy of today's arithmetic;
//   3. the vector evaluation of an isotropic law is its scalar law at the |B| the CALLER passes, bit for bit:
//      H = B nu(|B|), dH/dB composed as the 3D kernels compose it (nu I, then + 2 dnu/d(B^2) B B^T), w = w(|B|), at
//      random states including B = 0 with signed zeros, the knee, the table's nodes, its last point and beyond; a
//      |B| one ulp away from the vector's own norm must be the one used (the engines compute |B| in more than one
//      way); each part asked for alone has the same bits; the context (temperature, frame, strain) changes nothing;
//   4. the tangent is symmetric positive definite, with the eigenvalue dH/dB along B and nu across it; H is the
//      gradient of w and the tangent the Jacobian of H (central differences), for the knee, the table and a smooth
//      law defined here;
//   5. evaluation never throws (noexcept; at |B| far beyond the data, infinite and NaN) and records the use of the
//      law's continuation: the point's flag and the caller's tally (count, largest |B|), for a table beyond its last
//      point, never for the knee, and through the base class for a law that is not isotropic;
//   6. a law is immutable: evaluation of one law object from several threads at once gives the serial bits.
// Bit-for-bit comparisons are made where the compiler contracts no multiply-add (x86-64 without -march, the
// reference platform); elsewhere they are made to a few ulp.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <atomic>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "../src/magnetic_kernels.hpp"
#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/units.hpp"

namespace mk = axmp::magnetic;
using axmp::BHLaw;
using axmp::KneeBH;
using axmp::LawContext;
using axmp::LawRange;
using axmp::LawReport;
using axmp::LawUsage;
using axmp::LawWant;
using axmp::MagneticLaw;
using axmp::MagneticLawPoint;
using axmp::TableBH;

// ------------------------------------------------------------------------------------------- 1. the interface
// BHLaw is the isotropic subclass of MagneticLaw; the B-H laws stay BHLaws.
static_assert(std::is_base_of_v<MagneticLaw, BHLaw>, "BHLaw derives from MagneticLaw");
static_assert(std::is_convertible_v<const BHLaw*, const MagneticLaw*>, "publicly");
static_assert(std::is_base_of_v<BHLaw, KneeBH> && std::is_base_of_v<BHLaw, TableBH>, "the B-H laws are BHLaws");
static_assert(std::has_virtual_destructor_v<MagneticLaw>, "laws are owned through a MagneticLaw pointer");
static_assert(std::is_abstract_v<MagneticLaw> && std::is_abstract_v<BHLaw>, "both are interfaces");
// The scalar API, exactly as the engines and the kernels call it through a const BHLaw* (in C++17 a noexcept or an
// added overload would change these types or make them ambiguous).
static_assert(std::is_same_v<decltype(&BHLaw::H), double (BHLaw::*)(double) const>, "BHLaw::H unchanged");
static_assert(std::is_same_v<decltype(&BHLaw::dHdB), double (BHLaw::*)(double) const>, "BHLaw::dHdB unchanged");
static_assert(std::is_same_v<decltype(&BHLaw::energy), double (BHLaw::*)(double) const>, "BHLaw::energy unchanged");
static_assert(std::is_same_v<decltype(&BHLaw::nu), double (BHLaw::*)(double) const>, "BHLaw::nu unchanged");
static_assert(std::is_same_v<decltype(&BHLaw::dnu_dB2), double (BHLaw::*)(double) const>, "BHLaw::dnu_dB2 unchanged");
static_assert(std::is_same_v<decltype(&BHLaw::B_of_H), double (BHLaw::*)(double) const>, "BHLaw::B_of_H unchanged");
static_assert(std::is_same_v<decltype(&BHLaw::nu0), double (BHLaw::*)() const>, "BHLaw::nu0 unchanged");
static_assert(std::is_same_v<decltype(axmp::make_bh(std::declval<const axmp::spec::BHCurve&>())), std::unique_ptr<BHLaw>>,
              "make_bh unchanged: the engines keep std::vector<std::unique_ptr<BHLaw>>");
static_assert(std::is_constructible_v<KneeBH, double, double>, "KneeBH(mu_r, B_sat)");
static_assert(std::is_constructible_v<TableBH, std::vector<double>, std::vector<double>>, "TableBH(B, H)");
// The members of MagneticLaw.
static_assert(std::is_same_v<decltype(std::declval<const MagneticLaw&>().isotropic()), const BHLaw*>,
              "isotropic() returns the scalar view, or nullptr");
static_assert(noexcept(std::declval<const MagneticLaw&>().isotropic()), "isotropic() is noexcept");
static_assert(std::is_same_v<decltype(std::declval<const MagneticLaw&>().symmetric_tangent()), bool>, "");
static_assert(noexcept(std::declval<const MagneticLaw&>().symmetric_tangent()), "symmetric_tangent() is noexcept");
static_assert(std::is_same_v<decltype(std::declval<const MagneticLaw&>().thread_safe()), bool>, "");
static_assert(noexcept(std::declval<const MagneticLaw&>().thread_safe()), "thread_safe() is noexcept");
static_assert(std::is_same_v<decltype(std::declval<const MagneticLaw&>().range()), LawRange>, "");
static_assert(noexcept(std::declval<const MagneticLaw&>().range()), "range() is noexcept (and cheap)");
static_assert(std::is_same_v<decltype(std::declval<const MagneticLaw&>().report()), LawReport>, "");
static_assert(std::is_same_v<decltype(std::declval<const MagneticLaw&>().eval(
                                 std::declval<const double*>(), 0.0, std::declval<const LawContext&>(), 0u,
                                 std::declval<MagneticLawPoint&>())),
                             void>,
              "eval(B, |B|, context, want, out)");
static_assert(noexcept(std::declval<const MagneticLaw&>().eval(std::declval<const double*>(), 0.0,
                                                               std::declval<const LawContext&>(), 0u,
                                                               std::declval<MagneticLawPoint&>())),
              "eval never throws: Newton and its line search evaluate laws far outside their data");
// The point and the context: plain data (a plug-in's C ABI maps onto them; engines may store points).
static_assert(std::is_same_v<decltype(MagneticLawPoint::H), double[3]>, "");
static_assert(std::is_same_v<decltype(MagneticLawPoint::dHdB), double[3][3]>, "");
static_assert(std::is_same_v<decltype(MagneticLawPoint::w), double>, "");
static_assert(std::is_same_v<decltype(MagneticLawPoint::extrapolated), bool>, "");
static_assert(std::is_standard_layout_v<MagneticLawPoint> && std::is_trivially_copyable_v<MagneticLawPoint>, "");
static_assert(std::is_same_v<decltype(LawContext::T_K), double>, "");
static_assert(std::is_same_v<decltype(LawContext::frame), const double*>, "");
static_assert(std::is_same_v<decltype(LawContext::strain), const double*>, "");
static_assert(std::is_same_v<decltype(LawContext::state), const axmp::LawState*>, "the committed state, read only");
static_assert(std::is_same_v<decltype(LawContext::usage), LawUsage*>, "");
static_assert(std::is_standard_layout_v<LawContext> && std::is_trivially_copyable_v<LawContext>, "");
static_assert(std::is_same_v<decltype(LawUsage::evaluations), long long>, "");
static_assert(std::is_same_v<decltype(LawUsage::extrapolated), long long>, "");
static_assert(std::is_same_v<decltype(LawUsage::max_B_extrapolated), double>, "");
static_assert(std::is_same_v<decltype(LawRange::B_max_T), double>, "");
static_assert(std::is_same_v<decltype(LawReport::kind), std::string>, "");
static_assert(std::is_same_v<decltype(LawReport::isotropic), bool>, "");
static_assert(std::is_same_v<decltype(LawReport::symmetric_tangent), bool>, "");
static_assert(std::is_same_v<decltype(LawReport::range), LawRange>, "");
static_assert(std::is_same_v<decltype(LawReport::details), nlohmann::json>, "");
static_assert(LawWant::H == 1u && LawWant::tangent == 2u && LawWant::energy == 4u && LawWant::all == 7u, "");

namespace {

#if defined(__x86_64__) && !defined(__FP_FAST_FMA)
constexpr bool kBitwise = true;
#else
constexpr bool kBitwise = false;
#endif

int failures = 0;
long long checks = 0;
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
// identical bits (the sign of a zero and NaN payloads included) on the reference platform; within 4 ulp elsewhere
bool same(double a, double b) {
  if (kBitwise) return bits(a) == bits(b);
  if (a == b || (std::isnan(a) && std::isnan(b))) return true;
  const double ulp = std::nextafter(std::max(std::fabs(a), std::fabs(b)), std::numeric_limits<double>::infinity()) -
                     std::max(std::fabs(a), std::fabs(b));
  return std::fabs(a - b) <= 4 * ulp;
}
// an iterated result (B_of_H): bit for bit on the reference platform, to 1e-12 elsewhere
bool same_iterated(double a, double b) {
  if (kBitwise) return bits(a) == bits(b);
  return std::fabs(a - b) <= 1e-12 * std::fabs(b);
}
std::string num(double x) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}
std::string vec(const double v[3]) { return "(" + num(v[0]) + "," + num(v[1]) + "," + num(v[2]) + ")"; }

const double nu_vac = 1.0 / axmp::units::mu0;
const double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();

double norm3(const double v[3]) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
double dot3(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// MFEM's Vector::Norml2 (scaled sum of squares), which the 3D residual, tangent and energy mode 2 pass as |B|; it
// differs from sqrt(B.B) in the last bits now and then.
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

void random_unit(std::mt19937_64& g, double u[3]) {
  std::normal_distribution<double> n(0.0, 1.0);
  double s = 0;
  do {
    for (int i = 0; i < 3; ++i) u[i] = n(g);
    s = norm3(u);
  } while (s < 1e-3);
  for (int i = 0; i < 3; ++i) u[i] /= s;
}

// --------------------------------------------------------------------------- frozen copy of today's arithmetic
// The scalar B-H laws as materials.cpp computes them before the vector interface, copied verbatim (the table's
// construction check left out: the tables here are valid). The legacy laws must keep these bits: the engines
// evaluate them through the scalar API, and existing designs must not change.
namespace frozen {
using axmp::units::mu0;

class Law {
 public:
  virtual ~Law() = default;
  virtual double H(double B) const = 0;
  virtual double dHdB(double B) const = 0;
  virtual double energy(double B) const = 0;
  double nu(double B) const {
    if (B < 1e-12) return dHdB(0.0);
    return H(B) / B;
  }
  double dnu_dB2(double B) const {
    if (B < 1e-9) return 0.0;
    return (dHdB(B) - H(B) / B) / (2.0 * B * B);
  }
  double nu0() const { return dHdB(0.0); }
  double B_of_H(double h) const {
    if (h <= 0) return 0.0;
    double lo = 0, hi = std::max(h / dHdB(0.0), 1e-9);
    while (H(hi) < h) {
      lo = hi;
      hi *= 2;
    }
    double B = 0.5 * (lo + hi);
    for (int it = 0; it < 200; ++it) {
      const double f = H(B) - h;
      if (f > 0) hi = B;
      else lo = B;
      if (std::fabs(f) <= 1e-13 * h || hi - lo <= 1e-15 * hi) break;
      double Bn = B - f / dHdB(B);
      B = (Bn > lo && Bn < hi) ? Bn : 0.5 * (lo + hi);
    }
    return B;
  }
};

class Knee : public Law {
 public:
  Knee(double mu_r, double B_sat) : mur_(mu_r), Bs_(B_sat) {}
  double H(double B) const override {
    if (B <= Bs_) return B / (mu0 * mur_);
    return Bs_ / (mu0 * mur_) + (B - Bs_) / mu0;
  }
  double dHdB(double B) const override { return B <= Bs_ ? 1.0 / (mu0 * mur_) : 1.0 / mu0; }
  double energy(double B) const override {
    if (B <= Bs_) return 0.5 * B * B / (mu0 * mur_);
    double d = B - Bs_;
    return 0.5 * Bs_ * Bs_ / (mu0 * mur_) + Bs_ / (mu0 * mur_) * d + 0.5 * d * d / mu0;
  }

 private:
  double mur_, Bs_;
};

class Table : public Law {
 public:
  Table(std::vector<double> B, std::vector<double> H) : B_(std::move(B)), H_(std::move(H)) {
    if (B_.empty() || B_[0] != 0.0 || H_[0] != 0.0) {
      B_.insert(B_.begin(), 0.0);
      H_.insert(H_.begin(), 0.0);
    }
    const size_t n = B_.size();
    std::vector<double> d(n - 1);
    for (size_t i = 0; i + 1 < n; ++i) d[i] = (H_[i + 1] - H_[i]) / (B_[i + 1] - B_[i]);
    m_.assign(n, 0.0);
    m_[0] = d[0];
    m_[n - 1] = d[n - 2];
    for (size_t i = 1; i + 1 < n; ++i) m_[i] = (d[i - 1] * d[i] <= 0) ? 0.0 : 0.5 * (d[i - 1] + d[i]);
    for (size_t i = 0; i + 1 < n; ++i) {
      double a = m_[i] / d[i], b = m_[i + 1] / d[i];
      double s = a * a + b * b;
      if (s > 9.0) {
        double t = 3.0 / std::sqrt(s);
        m_[i] = t * a * d[i];
        m_[i + 1] = t * b * d[i];
      }
    }
    E_.assign(n, 0.0);
    for (size_t i = 0; i + 1 < n; ++i) {
      double bm = 0.5 * (B_[i] + B_[i + 1]);
      E_[i + 1] = E_[i] + (B_[i + 1] - B_[i]) / 6.0 * (H_[i] + 4.0 * this->H(bm) + H_[i + 1]);
    }
  }
  double H(double B) const override {
    if (B >= B_.back()) return H_.back() + (B - B_.back()) / mu0;
    int i = seg(B);
    double h = B_[i + 1] - B_[i], t = (B - B_[i]) / h;
    double h00 = (1 + 2 * t) * (1 - t) * (1 - t), h10 = t * (1 - t) * (1 - t);
    double h01 = t * t * (3 - 2 * t), h11 = t * t * (t - 1);
    return h00 * H_[i] + h10 * h * m_[i] + h01 * H_[i + 1] + h11 * h * m_[i + 1];
  }
  double dHdB(double B) const override {
    if (B >= B_.back()) return 1.0 / mu0;
    int i = seg(B);
    double h = B_[i + 1] - B_[i], t = (B - B_[i]) / h;
    double d00 = 6 * t * t - 6 * t, d10 = 3 * t * t - 4 * t + 1, d01 = -6 * t * t + 6 * t, d11 = 3 * t * t - 2 * t;
    return (d00 * H_[i] + d01 * H_[i + 1]) / h + d10 * m_[i] + d11 * m_[i + 1];
  }
  double energy(double B) const override {
    if (B >= B_.back()) {
      double d = B - B_.back();
      return E_.back() + H_.back() * d + 0.5 * d * d / mu0;
    }
    int i = seg(B);
    double bm = 0.5 * (B_[i] + B);
    return E_[i] + (B - B_[i]) / 6.0 * (H_[i] + 4.0 * H(bm) + H(B));
  }

 private:
  std::vector<double> B_, H_, m_, E_;
  int seg(double B) const {
    auto it = std::upper_bound(B_.begin(), B_.end(), B);
    int i = static_cast<int>(it - B_.begin()) - 1;
    return std::clamp(i, 0, static_cast<int>(B_.size()) - 2);
  }
};
}  // namespace frozen

// ------------------------------------------------------------------------------------------- laws defined here
// A smooth isotropic law (generic, not a material): H = nu_i B (1 + (B/B_k)^2), w = nu_i (B^2/2 + B^4/(4 B_k^2)).
// It is written as a new isotropic law would be: a BHLaw overriding H, dHdB, energy, range and report only; its
// vector evaluation is the base class's.
class CubicBH final : public BHLaw {
 public:
  CubicBH(double mu_i, double B_k) : nui_(nu_vac / mu_i), Bk2_(B_k * B_k) {}
  double H(double B) const override { return nui_ * B * (1.0 + B * B / Bk2_); }
  double dHdB(double B) const override { return nui_ * (1.0 + 3.0 * B * B / Bk2_); }
  double energy(double B) const override { return nui_ * (0.5 * B * B + 0.25 * B * B * B * B / Bk2_); }
  LawRange range() const noexcept override { return LawRange{}; }
  LawReport report() const override {
    LawReport r;
    r.kind = "test_cubic";
    r.isotropic = true;
    r.symmetric_tangent = true;
    r.range = range();
    return r;
  }

 private:
  double nui_, Bk2_;
};

// A law that is not isotropic: H = R^T N (R B - B_r) with N diagonal (the material axes are R B, R the context's
// frame or the identity), w = (R B - B_r) . N (R B - B_r) / 2 - B_r . N B_r / 2; data up to |B| = 1.5 T. It writes
// only the parts asked for. It is written as a later law would be (override evaluate, range and report only) and
// checks the base class: its defaults, that eval hands the call over unchanged, and the tally.
class OrthoLaw final : public MagneticLaw {
 public:
  OrthoLaw(std::array<double, 3> N, std::array<double, 3> Br) : N_(N), Br_(Br) {}
  LawRange range() const noexcept override {
    LawRange r;
    r.B_max_T = 1.5;
    return r;
  }
  LawReport report() const override {
    LawReport r;
    r.kind = "test_orthotropic";
    r.isotropic = false;
    r.symmetric_tangent = true;
    r.range = range();
    return r;
  }

 protected:
  void evaluate(const double B[3], double Bnorm, const LawContext& ctx, unsigned want,
                MagneticLawPoint& out) const noexcept override {
    static const double I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double* R = ctx.frame ? ctx.frame : I;
    double b[3], h[3];
    for (int i = 0; i < 3; ++i) {
      b[i] = R[3 * i] * B[0] + R[3 * i + 1] * B[1] + R[3 * i + 2] * B[2] - Br_[i];
      h[i] = N_[i] * b[i];
    }
    if (want & LawWant::H)
      for (int i = 0; i < 3; ++i) out.H[i] = R[i] * h[0] + R[3 + i] * h[1] + R[6 + i] * h[2];
    if (want & LawWant::tangent)
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          out.dHdB[i][j] = R[i] * N_[0] * R[j] + R[3 + i] * N_[1] * R[3 + j] + R[6 + i] * N_[2] * R[6 + j];
    if (want & LawWant::energy) {
      double w = 0;
      for (int i = 0; i < 3; ++i) w += 0.5 * N_[i] * (b[i] * b[i] - Br_[i] * Br_[i]);
      out.w = w;
    }
    out.extrapolated = Bnorm > 1.5;
  }

 private:
  std::array<double, 3> N_, Br_;
};

// ------------------------------------------------------------------------------------------- cases
struct Case {
  std::string name;
  const BHLaw* law;             // the law under test
  const frozen::Law* ref;       // today's arithmetic of the same law (nullptr for a law defined here)
  std::vector<double> special;  // |B| visited exactly and one ulp either side: the knee, the nodes, the last point
  std::vector<double> kinks;    // |B| where dH/dB jumps
  double data_end;              // the expected range().B_max_T
  std::string kind;             // the expected report().kind ("" for a law defined here)
  double scale;                 // a typical |B| of the law, T
};

// Synthetic, generic soft-magnetic tables (monotone; not a material of any vendor).
const std::vector<double> kT1B = {0.2, 0.5, 1.0, 1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 3.0};  // the origin is prepended
const std::vector<double> kT1H = {60, 120, 220, 450, 900, 2600, 9000, 40000, 150000, 480000};
const std::vector<double> kT2B = {0.0, 0.5, 1.0, 1.3, 1.5, 1.6};  // given from the origin; high permeability
const std::vector<double> kT2H = {0.0, 5.0, 12.0, 40.0, 300.0, 3000.0};
const std::vector<double> kT3B = {1.2};  // one point: the origin is prepended
const std::vector<double> kT3H = {800.0};

std::vector<double> with_origin(std::vector<double> v) {
  if (v.empty() || v[0] != 0.0) v.insert(v.begin(), 0.0);
  return v;
}

// The vector states of a case: zeros with signs, tiny fields, the special magnitudes exactly and one ulp either side
// (along each axis with both signs, where |B| is exact, and in a random direction, where it is not), far beyond the
// data, and random magnitudes.
std::vector<std::array<double, 3>> vector_states(const Case& C, std::mt19937_64& g) {
  std::vector<std::array<double, 3>> S;
  S.push_back({0.0, 0.0, 0.0});
  S.push_back({-0.0, 0.0, -0.0});
  S.push_back({-0.0, -0.0, -0.0});
  auto along = [&](double b) {
    for (int k = 0; k < 3; ++k)
      for (double s : {1.0, -1.0}) {
        std::array<double, 3> v = {0.0, 0.0, 0.0};
        v[k] = s * b;
        S.push_back(v);
      }
    double u[3];
    random_unit(g, u);
    S.push_back({b * u[0], b * u[1], b * u[2]});
  };
  for (double b : {1e-300, 1e-200, 1e-13, 1e-12, 1e-10, 1e-9, 2e-9, 1e-7, 1e-4}) along(b);
  for (double b : C.special) {
    along(b);
    along(std::nextafter(b, 0.0));
    along(std::nextafter(b, kInf));
  }
  for (double f : {2.0, 10.0, 1e3, 1e6}) along(f * C.scale);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  for (int k = 0; k < 300; ++k) along(1.4 * C.scale * U(g));
  for (int k = 0; k < 100; ++k) along(std::pow(10.0, -8.0 + 10.0 * U(g)));
  return S;
}

// ------------------------------------------------------------------------------------------- 2. today's bits
void test_scalar_unchanged(const Case& C, std::mt19937_64& g) {
  if (!C.ref) return;
  const BHLaw& L = *C.law;
  const frozen::Law& F = *C.ref;
  std::vector<double> bs = {0.0, -0.0, 1e-300, 1e-13, 1e-12, std::nextafter(1e-12, 0.0), 1e-10, 1e-9,
                            std::nextafter(1e-9, 0.0), 1e-7, 1e-4, 1e3, 1e6};
  for (double b : C.special)
    for (double x : {b, std::nextafter(b, 0.0), std::nextafter(b, kInf)}) bs.push_back(x);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  for (int k = 0; k < 400; ++k) bs.push_back(1.4 * C.scale * U(g));
  for (int k = 0; k < 200; ++k) bs.push_back(std::pow(10.0, -8.0 + 10.0 * U(g)));
  for (double b : bs) {
    const std::string at = C.name + " B=" + num(b);
    check(same(L.H(b), F.H(b)), "H(B) is today's: " + at);
    check(same(L.dHdB(b), F.dHdB(b)), "dHdB(B) is today's: " + at);
    check(same(L.energy(b), F.energy(b)), "energy(B) is today's: " + at);
    check(same(L.nu(b), F.nu(b)), "nu(B) is today's: " + at);
    check(same(L.dnu_dB2(b), F.dnu_dB2(b)), "dnu_dB2(B) is today's: " + at);
  }
  check(same(L.nu0(), F.nu0()), "nu0() is today's: " + C.name);
  // the inverse law (the toroidal-field path of the axisymmetric model calls it)
  std::vector<double> hs = {0.0, -1.0, 1e-6, 1.0};
  for (double b : C.special) hs.push_back(F.H(b));
  for (int k = 0; k < 150; ++k) hs.push_back(std::pow(10.0, -3.0 + 10.0 * U(g)));
  for (double h : hs)
    check(same_iterated(L.B_of_H(h), F.B_of_H(h)), "B_of_H(H) is today's: " + C.name + " H=" + num(h));
}

// ------------------------------------------------------------------------------------------- 3. vector = scalar
// What the vector evaluation of an isotropic law must be, composed as the 3D kernels compose it at the |B| passed.
void expected_isotropic(const BHLaw& L, const double B[3], double Bn, double H[3], double K[3][3], double& w) {
  const double nu = L.nu(Bn);
  for (int i = 0; i < 3; ++i) H[i] = B[i] * nu;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) K[i][j] = 0.0;
  for (int i = 0; i < 3; ++i) K[i][i] = nu;
  const double d2 = 2.0 * L.dnu_dB2(Bn);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) K[i][j] += d2 * B[i] * B[j];
  w = L.energy(Bn);
}

void fill(MagneticLawPoint& p, double x) {
  for (int i = 0; i < 3; ++i) {
    p.H[i] = x;
    for (int j = 0; j < 3; ++j) p.dHdB[i][j] = x;
  }
  p.w = x;
  p.extrapolated = true;
}

void test_vector_is_scalar(const Case& C, std::mt19937_64& g) {
  const BHLaw& L = *C.law;
  const MagneticLaw& M = L;  // through the base class, as the engines will call it
  check(M.isotropic() == &L, "isotropic() is the law's own scalar view: " + C.name);
  check(M.symmetric_tangent(), "an isotropic law has a symmetric tangent: " + C.name);
  check(M.thread_safe(), "an isotropic law is thread safe: " + C.name);
  const double data_end = M.range().B_max_T;
  if (!C.kind.empty()) {
    check(data_end == C.data_end || (std::isinf(data_end) && std::isinf(C.data_end) && data_end > 0),
          "range(): the data end at " + num(C.data_end) + " T: " + C.name + " got " + num(data_end));
    const LawReport r = M.report();
    check(r.kind == C.kind, "report().kind is '" + C.kind + "': " + C.name + " got '" + r.kind + "'");
    check(r.isotropic && r.symmetric_tangent, "report() says isotropic, symmetric tangent: " + C.name);
    check(bits(r.range.B_max_T) == bits(data_end), "report().range is range(): " + C.name);
    check(r.details.is_object(), "report().details is a JSON object: " + C.name);
  }
  // a context full of things an isotropic B-H law does not depend on
  const double c = std::cos(0.7), s = std::sin(0.7);
  const double frame[9] = {c, -s, 0, s, c, 0, 0, 0, 1};
  const double strain[6] = {1e-3, -2e-4, 5e-4, 1e-4, 0.0, -3e-4};
  LawUsage usage;
  LawContext busy;
  busy.T_K = 4.2;
  busy.frame = frame;
  busy.strain = strain;
  busy.usage = &usage;
  const LawContext plain{};
  // a tally that must not depend on which parts are asked for
  LawUsage by_want;
  LawContext wctx;
  wctx.usage = &by_want;
  long long n_by = 0, ne_by = 0;
  double mx_by = 0.0;
  long long n_eval = 0, n_extrap = 0;
  double max_extrap = 0.0;
  for (const auto& Bv : vector_states(C, g)) {
    const double B[3] = {Bv[0], Bv[1], Bv[2]};
    const double ns = scaled_norm(B), nq = std::sqrt(dot3(B, B));
    // the |B| of the call site: MFEM's Norml2, sqrt(B.B), or one ulp away from either (the law must use the one it
    // is given, not compute its own)
    std::vector<double> norms = {ns, nq, std::nextafter(ns, kInf)};
    if (nq > 0) norms.push_back(std::nextafter(nq, 0.0));
    for (double Bn : norms) {
      const std::string at = C.name + " B=" + vec(B) + " |B|=" + num(Bn);
      double H[3], K[3][3], w;
      expected_isotropic(L, B, Bn, H, K, w);
      MagneticLawPoint p;
      fill(p, kNaN);
      M.eval(B, Bn, plain, LawWant::all, p);
      for (int i = 0; i < 3; ++i)
        check(same(p.H[i], H[i]), "vector H is B nu(|B| passed): " + at + " i=" + std::to_string(i) + " got " +
                                      num(p.H[i]) + " want " + num(H[i]));
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          check(same(p.dHdB[i][j], K[i][j]), "vector tangent is nu I + 2 dnu B B^T, composed as the kernels: " + at +
                                                 " (" + std::to_string(i) + "," + std::to_string(j) + ") got " +
                                                 num(p.dHdB[i][j]) + " want " + num(K[i][j]));
      check(same(p.w, w), "vector w is w(|B| passed): " + at + " got " + num(p.w) + " want " + num(w));
      check(p.extrapolated == (Bn > data_end), "extrapolated iff |B| passed > range().B_max_T: " + at);
      // the same bits as the 3D kernels of the engines give for this law
      double F[3], Kk[3][3];
      mk::flux_3d(&L, 0.0, B, Bn, nullptr, F);
      mk::tangent_3d(&L, 0.0, B, Bn, nullptr, false, Kk);
      const double wk = mk::energy_density_3d(&L, 0.0, B, Bn, dot3(B, B), nullptr);
      for (int i = 0; i < 3; ++i) check(same(p.H[i], F[i]), "vector H equals the kernel's flux: " + at);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) check(same(p.dHdB[i][j], Kk[i][j]), "vector tangent equals the kernel's: " + at);
      check(same(p.w, wk), "vector w equals the kernel's energy density: " + at);
      // each part asked for alone: the same bits
      for (unsigned want : {LawWant::H, LawWant::tangent, LawWant::energy, LawWant::H | LawWant::energy,
                            LawWant::H | LawWant::tangent}) {
        MagneticLawPoint q;
        fill(q, 12345.0);
        M.eval(B, Bn, plain, want, q);
        MagneticLawPoint q2;
        M.eval(B, Bn, wctx, want, q2);
        ++n_by;
        if (Bn > data_end) {
          ++ne_by;
          mx_by = std::max(mx_by, Bn);
        }
        if (want & LawWant::H)
          for (int i = 0; i < 3; ++i) check(bits(q.H[i]) == bits(p.H[i]), "H alone: same bits: " + at);
        if (want & LawWant::tangent)
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
              check(bits(q.dHdB[i][j]) == bits(p.dHdB[i][j]), "tangent alone: same bits: " + at);
        if (want & LawWant::energy) check(bits(q.w) == bits(p.w), "w alone: same bits: " + at);
        check(q.extrapolated == p.extrapolated, "the flag is written whatever is asked for: " + at);
      }
      // temperature, frame and strain do not change an isotropic B-H law
      MagneticLawPoint r;
      fill(r, kNaN);
      M.eval(B, Bn, busy, LawWant::all, r);
      ++n_eval;
      if (r.extrapolated) {
        ++n_extrap;
        max_extrap = std::max(max_extrap, Bn);
      }
      bool eq = bits(r.w) == bits(p.w) && r.extrapolated == p.extrapolated;
      for (int i = 0; i < 3; ++i) {
        eq = eq && bits(r.H[i]) == bits(p.H[i]);
        for (int j = 0; j < 3; ++j) eq = eq && bits(r.dHdB[i][j]) == bits(p.dHdB[i][j]);
      }
      check(eq, "the context (temperature, frame, strain, tally) does not change an isotropic B-H law: " + at);
    }
  }
  check(by_want.evaluations == n_by && by_want.extrapolated == ne_by && bits(by_want.max_B_extrapolated) == bits(mx_by),
        "the tally does not depend on the parts asked for (H, tangent, energy alone or together): " + C.name +
            " got " + std::to_string(by_want.evaluations) + "/" + std::to_string(by_want.extrapolated) + "/" +
            num(by_want.max_B_extrapolated) + " want " + std::to_string(n_by) + "/" + std::to_string(ne_by) + "/" +
            num(mx_by));
  check(usage.evaluations == n_eval && usage.extrapolated == n_extrap &&
            bits(usage.max_B_extrapolated) == bits(max_extrap),
        "the tally counts every evaluation and those beyond the data, with the largest |B|: " + C.name + " got " +
            std::to_string(usage.evaluations) + "/" + std::to_string(usage.extrapolated) + "/" +
            num(usage.max_B_extrapolated) + " want " + std::to_string(n_eval) + "/" + std::to_string(n_extrap) + "/" +
            num(max_extrap));
  if (C.data_end < 1e3) check(n_extrap > 0, "states beyond the data were visited: " + C.name);
}

// ------------------------------------------------------------------------------------------- 4. derivatives
double dist_to_kink(const Case& C, double b) {
  double d = kInf;
  for (double k : C.kinks) d = std::min(d, std::fabs(b - k));
  return d;
}

void eval_at(const MagneticLaw& M, const double B[3], unsigned want, MagneticLawPoint& p) {
  M.eval(B, std::sqrt(dot3(B, B)), LawContext{}, want, p);
}

void test_derivatives(const Case& C, std::mt19937_64& g) {
  const MagneticLaw& M = *C.law;
  const BHLaw& L = *C.law;
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::vector<double> mags;
  for (int k = 0; k < 6; ++k) {
    for (double f : {0.02, 0.1, 0.3, 0.6, 0.9, 1.1, 1.3, 1.6, 2.5, 10.0})
      mags.push_back(f * C.scale * (1 + 0.01 * U(g)));
    for (double b : {1e-7, 1e-5, 1e-3}) mags.push_back(b);
    for (double kink : C.kinks)
      for (double rel : {-3e-3, -1e-3, 1e-3, 3e-3}) mags.push_back(kink * (1 + rel));
  }
  int n = 0;
  for (double bt : mags) {
    double u[3], B[3];
    random_unit(g, u);
    for (int i = 0; i < 3; ++i) B[i] = bt * u[i];
    const double dk = dist_to_kink(C, bt);
    // step: small against |B| and against the distance to a kink; not so small that round-off dominates
    double h = bt < 1e-2 ? 1e-5 : 1e-6 * std::max(bt, 1.0);
    h = std::min(h, 0.05 * dk);
    if (bt < 1e-2 && dk < 1e-2) h = 1e-6;
    if (h <= 0 || (bt > 1e-2 && bt <= 2 * h)) continue;
    ++n;
    const std::string at = C.name + " |B|=" + num(bt) + " h=" + num(h);
    MagneticLawPoint p;
    eval_at(M, B, LawWant::all, p);
    const double nu = L.nu(bt), Hscale = nu * bt + L.nu0() * 1e-3, wscale = std::fabs(p.w);
    // H is the gradient of w
    for (int k = 0; k < 4; ++k) {
      double d[3] = {0, 0, 0};
      if (k < 3) d[k] = 1;
      else random_unit(g, d);
      double Bp[3], Bm[3];
      for (int i = 0; i < 3; ++i) {
        Bp[i] = B[i] + h * d[i];
        Bm[i] = B[i] - h * d[i];
      }
      MagneticLawPoint pp, pm;
      eval_at(M, Bp, LawWant::energy, pp);
      eval_at(M, Bm, LawWant::energy, pm);
      const double fd = (pp.w - pm.w) / (2 * h), an = dot3(p.H, d);
      const double tol = 1e-6 * Hscale + 8e-16 * wscale / h;
      check(std::fabs(fd - an) <= tol, "H is the gradient of w: " + at + " direction " + std::to_string(k) + ": fd " +
                                           num(fd) + " H.d " + num(an));
    }
    // the tangent is the Jacobian of H
    double Kmax = 0;
    for (auto& row : p.dHdB)
      for (double x : row) Kmax = std::max(Kmax, std::fabs(x));
    for (int j = 0; j < 3; ++j) {
      double Bp[3] = {B[0], B[1], B[2]}, Bm[3] = {B[0], B[1], B[2]};
      Bp[j] += h;
      Bm[j] -= h;
      MagneticLawPoint pp, pm;
      eval_at(M, Bp, LawWant::H, pp);
      eval_at(M, Bm, LawWant::H, pm);
      for (int i = 0; i < 3; ++i) {
        const double fd = (pp.H[i] - pm.H[i]) / (2 * h);
        // near zero a table's nu = nu0 + a |B| + ... is not smooth at the scale of the step
        const double tol = (bt < 1e-2 ? 1e-4 : 2e-6) * Kmax + 8e-16 * Hscale / h;
        check(std::fabs(fd - p.dHdB[i][j]) <= tol, "the tangent is the Jacobian of H: " + at + " (" +
                                                       std::to_string(i) + "," + std::to_string(j) + "): fd " +
                                                       num(fd) + " K " + num(p.dHdB[i][j]));
      }
    }
    // symmetric positive definite, with the eigenvalue dH/dB along B and nu across it
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < i; ++j)
        check(std::fabs(p.dHdB[i][j] - p.dHdB[j][i]) <= 1e-14 * Kmax, "the tangent is symmetric: " + at);
    double A[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) A[i][j] = 0.5 * (p.dHdB[i][j] + p.dHdB[j][i]);
    bool pd = true;  // Cholesky
    for (int j = 0; j < 3 && pd; ++j) {
      double dj = A[j][j];
      for (int k = 0; k < j; ++k) dj -= A[j][k] * A[j][k];
      if (!(dj > 0)) {
        pd = false;
        break;
      }
      A[j][j] = std::sqrt(dj);
      for (int i = j + 1; i < 3; ++i) {
        double x = A[i][j];
        for (int k = 0; k < j; ++k) x -= A[i][k] * A[j][k];
        A[i][j] = x / A[j][j];
      }
    }
    check(pd, "the tangent is positive definite: " + at);
    double t[3], v[3];
    random_unit(g, v);
    const double vu = dot3(v, u);
    for (int i = 0; i < 3; ++i) t[i] = v[i] - vu * u[i];
    const double tn = norm3(t);
    for (int i = 0; i < 3; ++i) t[i] /= tn;
    const double lam_par = L.dHdB(bt), lam_perp = nu;
    // below 1e-9 T the scalar law sets dnu/d(B^2) to 0, so the parallel eigenvalue is nu there (equal to dH/dB to
    // O(|B|))
    const double etol = 1e-12 * Kmax + (bt < 1e-6 ? 1e-6 * Kmax : 0.0);
    for (int i = 0; i < 3; ++i) {
      double Ku = 0, Kt = 0;
      for (int j = 0; j < 3; ++j) {
        Ku += p.dHdB[i][j] * u[j];
        Kt += p.dHdB[i][j] * t[j];
      }
      check(std::fabs(Ku - lam_par * u[i]) <= etol, "along B the tangent's eigenvalue is dH/dB: " + at);
      check(std::fabs(Kt - lam_perp * t[i]) <= etol, "across B the tangent's eigenvalue is nu = H/B: " + at);
    }
  }
  check(n > 40, "derivative checks were made: " + C.name);
}

// ------------------------------------------------------------------------------------------- 5. never throws, records
bool finite_point(const MagneticLawPoint& p) {
  bool ok = std::isfinite(p.w);
  for (int i = 0; i < 3; ++i) {
    ok = ok && std::isfinite(p.H[i]);
    for (int j = 0; j < 3; ++j) ok = ok && std::isfinite(p.dHdB[i][j]);
  }
  return ok;
}

void test_out_of_range(const Case& C) {
  const MagneticLaw& M = *C.law;
  const double end = M.range().B_max_T;
  LawUsage u;
  LawContext ctx;
  ctx.usage = &u;
  long long n = 0, ne = 0;
  double mx = 0;
  std::vector<double> bs = {0.0, 0.5 * C.scale, C.scale, 3.0, 3.5, 30.0, 3e3, 1e6};
  if (std::isfinite(end)) bs.insert(bs.end(), {end, std::nextafter(end, 0.0), std::nextafter(end, kInf), 1.5 * end});
  for (double b : bs) {
    for (int axis = 0; axis < 3; ++axis) {
      double B[3] = {0, 0, 0};
      B[axis] = (axis == 1 ? -b : b);
      MagneticLawPoint p;
      fill(p, kNaN);
      bool threw = false;
      try {
        M.eval(B, b, ctx, LawWant::all, p);
      } catch (...) {
        threw = true;
      }
      const std::string at = C.name + " |B|=" + num(b);
      check(!threw, "eval does not throw: " + at);
      check(p.extrapolated == (b > end), "the point says whether the continuation was used: " + at);
      check(finite_point(p), "finite H, tangent and w up to 1e6 T, far beyond any data: " + at);
      ++n;
      if (b > end) {
        ++ne;
        mx = std::max(mx, b);
      }
    }
  }
  check(u.evaluations == n && u.extrapolated == ne && u.max_B_extrapolated == mx,
        "the caller's tally: " + C.name + " got " + std::to_string(u.evaluations) + "/" +
            std::to_string(u.extrapolated) + "/" + num(u.max_B_extrapolated) + " want " + std::to_string(n) + "/" +
            std::to_string(ne) + "/" + num(mx));
  if (C.kind == "knee") check(ne == 0, "the knee law has no data end: never extrapolated");
  if (C.kind == "table") check(ne > 0, "the table is extrapolated beyond its last point");
  // infinite and NaN fields: no exception, no crash (the values are not specified; the engines check finiteness)
  for (double b : {1e300, kInf, kNaN}) {
    const double B[3] = {b, 0.0, -b};
    const double Bn = std::sqrt(dot3(B, B));
    MagneticLawPoint p;
    bool threw = false;
    try {
      M.eval(B, Bn, ctx, LawWant::all, p);
    } catch (...) {
      threw = true;
    }
    check(!threw, "eval does not throw at |B|=" + num(Bn) + ": " + C.name);
    if (b == kInf) check(p.extrapolated == (Bn > end), "an infinite |B| is beyond a finite data end: " + C.name);
  }
  // NaN is not beyond the data: not flagged, but counted as an evaluation
  {
    LawUsage un;
    LawContext cn;
    cn.usage = &un;
    const double Bnan[3] = {kNaN, 0.0, 0.0};
    MagneticLawPoint p;
    M.eval(Bnan, kNaN, cn, LawWant::all, p);
    check(!p.extrapolated, "a NaN |B| is not flagged extrapolated: " + C.name);
    check(un.evaluations == 1 && un.extrapolated == 0 && un.max_B_extrapolated == 0.0,
          "a NaN |B| is counted as an evaluation and never as extrapolated: " + C.name);
  }
  // no tally: nothing is recorded, nothing breaks
  const double B[3] = {0, 0, 2 * C.scale};
  MagneticLawPoint p;
  M.eval(B, 2 * C.scale, LawContext{}, LawWant::all, p);
  check(p.extrapolated == (2 * C.scale > end), "without a tally the point still carries the flag: " + C.name);
}

// The base class, through a law that is not isotropic: defaults, the call handed over unchanged, the tally.
void test_base_class() {
  const OrthoLaw ortho({100.0, 300.0, 900.0}, {0.0, 0.0, 0.0});
  const MagneticLaw& M = ortho;
  check(M.isotropic() == nullptr, "a law that is not isotropic has no scalar view (default)");
  check(M.symmetric_tangent(), "symmetric_tangent() defaults to true");
  check(M.thread_safe(), "thread_safe() defaults to true");
  // the context reaches the law: a frame turning the material axes by 90 degrees about z
  const double Rz[9] = {0, -1, 0, 1, 0, 0, 0, 0, 1};  // material components R B
  const double B[3] = {1.0, 0.0, 0.0};
  MagneticLawPoint a, b;
  fill(a, kNaN);
  fill(b, kNaN);
  LawContext with_frame;
  with_frame.frame = Rz;
  M.eval(B, 1.0, LawContext{}, LawWant::all, a);
  M.eval(B, 1.0, with_frame, LawWant::all, b);
  check(a.H[0] == 100.0 && a.H[1] == 0.0 && a.H[2] == 0.0, "the law sees no frame by default: H=" + vec(a.H));
  check(b.H[0] == 300.0 && b.H[1] == 0.0 && b.H[2] == 0.0, "the law sees the context's frame: H=" + vec(b.H));
  check(a.w == 50.0 && b.w == 150.0, "w with and without the frame");
  check(!a.extrapolated && !b.extrapolated, "within the data");
  // what is asked for reaches the law, and eval writes nothing else into the point
  for (unsigned want : {LawWant::H, LawWant::tangent, LawWant::energy}) {
    MagneticLawPoint q;
    fill(q, 12345.0);
    q.extrapolated = true;
    M.eval(B, 1.0, LawContext{}, want, q);
    check((q.H[0] == 12345.0) == !(want & LawWant::H), "eval hands 'want' over unchanged (H)");
    check((q.dHdB[1][2] == 12345.0) == !(want & LawWant::tangent), "eval hands 'want' over unchanged (tangent)");
    check((q.w == 12345.0) == !(want & LawWant::energy), "eval hands 'want' over unchanged (w)");
    check(!q.extrapolated, "the law's flag is what eval returns");
  }
  // the tally is kept by the base class for every law
  LawUsage u;
  LawContext ctx;
  ctx.usage = &u;
  const double mags[] = {0.0, 1.0, 1.5, std::nextafter(1.5, 2.0), 2.0, 40.0, 3.0};
  const unsigned wants[] = {LawWant::H, LawWant::tangent, LawWant::energy, LawWant::all};
  int wi = 0;
  for (double m : mags) {
    const double Bm[3] = {0.0, m, 0.0};
    MagneticLawPoint q;
    M.eval(Bm, m, ctx, wants[wi++ % 4], q);  // the tally does not depend on the parts asked for
  }
  check(u.evaluations == 7 && u.extrapolated == 4 && u.max_B_extrapolated == 40.0,
        "the base class tallies a law that is not isotropic: got " + std::to_string(u.evaluations) + "/" +
            std::to_string(u.extrapolated) + "/" + num(u.max_B_extrapolated));
  // tallies of several threads are merged
  LawUsage v;
  v.evaluations = 5;
  v.extrapolated = 2;
  v.max_B_extrapolated = 77.0;
  LawUsage z;
  u.merge(v);
  check(u.evaluations == 12 && u.extrapolated == 6 && u.max_B_extrapolated == 77.0, "merge adds and takes the max");
  u.merge(z);
  check(u.evaluations == 12 && u.extrapolated == 6 && u.max_B_extrapolated == 77.0, "merging an empty tally");
  // defaults of the plain structs
  const LawContext d{};
  check(std::isnan(d.T_K) && !d.frame && !d.strain && !d.state && !d.usage,
        "LawContext{}: no temperature (NaN: the law's own), no frame, strain, state or tally");
  check(z.evaluations == 0 && z.extrapolated == 0 && z.max_B_extrapolated == 0.0, "LawUsage{} is empty");
  check(std::isinf(LawRange{}.B_max_T) && LawRange{}.B_max_T > 0, "LawRange{}: no data end");
}

// ------------------------------------------------------------------------------------------- 6. immutable
void test_threads(const std::vector<Case>& cases, std::mt19937_64& g) {
  struct Item {
    const MagneticLaw* law;
    double B[3];
    double Bn;
  };
  std::vector<Item> items;
  std::uniform_real_distribution<double> U(0.0, 1.0);
  for (const Case& C : cases)
    for (int k = 0; k < 400; ++k) {
      Item it;
      it.law = C.law;
      double u[3];
      random_unit(g, u);
      const double b = 2.0 * C.scale * U(g);
      for (int i = 0; i < 3; ++i) it.B[i] = b * u[i];
      it.Bn = scaled_norm(it.B);
      items.push_back(it);
    }
  auto run = [&](std::vector<MagneticLawPoint>& out, LawUsage& u) {
    LawContext ctx;
    ctx.usage = &u;
    out.resize(items.size());
    for (int rep = 0; rep < 5; ++rep)
      for (size_t k = 0; k < items.size(); ++k) items[k].law->eval(items[k].B, items[k].Bn, ctx, LawWant::all, out[k]);
  };
  std::vector<MagneticLawPoint> serial;
  LawUsage su;
  run(serial, su);
  const int nt = 4;
  std::vector<std::vector<MagneticLawPoint>> res(nt);
  std::vector<LawUsage> us(nt);
  std::vector<std::thread> th;
  for (int t = 0; t < nt; ++t) th.emplace_back([&, t] { run(res[t], us[t]); });
  for (auto& x : th) x.join();
  for (int t = 0; t < nt; ++t) {
    bool eq = true;
    for (size_t k = 0; k < items.size(); ++k) {
      eq = eq && bits(res[t][k].w) == bits(serial[k].w) && res[t][k].extrapolated == serial[k].extrapolated;
      for (int i = 0; i < 3; ++i) {
        eq = eq && bits(res[t][k].H[i]) == bits(serial[k].H[i]);
        for (int j = 0; j < 3; ++j) eq = eq && bits(res[t][k].dHdB[i][j]) == bits(serial[k].dHdB[i][j]);
      }
    }
    check(eq, "thread " + std::to_string(t) + " evaluates the shared laws to the serial bits");
    check(us[t].evaluations == su.evaluations && us[t].extrapolated == su.extrapolated &&
              bits(us[t].max_B_extrapolated) == bits(su.max_B_extrapolated),
          "thread " + std::to_string(t) + " keeps its own tally");
  }
  // Contention: all threads start together and hammer each law with two distinct fields (thread t takes field t%2), so
  // that any state a law keeps between calls (a cache, a last argument) is overwritten between a thread's own calls.
  // A racy cache gives a wrong value within a few thousand calls; the count is large enough to make that all but
  // certain, and the check is on the bits.
  for (const Case& C : cases) {
    const double bs[2] = {0.3 * C.scale, 1.7 * C.scale};
    MagneticLawPoint ref[2];
    double Bv[2][3];
    for (int k = 0; k < 2; ++k) {
      Bv[k][0] = bs[k] * 0.6;
      Bv[k][1] = -bs[k] * 0.48;
      Bv[k][2] = bs[k] * 0.64;
      C.law->eval(Bv[k], scaled_norm(Bv[k]), LawContext{}, LawWant::all, ref[k]);
    }
    std::atomic<bool> go{false};
    std::atomic<int> bad{0};
    std::vector<std::thread> hammer;
    for (int t = 0; t < 4; ++t)
      hammer.emplace_back([&, t] {
        const int k = t % 2;
        const double Bn = scaled_norm(Bv[k]);
        while (!go.load()) {
        }
        int mism = 0;
        for (int rep = 0; rep < 50000; ++rep) {
          MagneticLawPoint p;
          C.law->eval(Bv[k], Bn, LawContext{}, LawWant::all, p);
          if (bits(p.w) != bits(ref[k].w) || bits(p.H[0]) != bits(ref[k].H[0]) || bits(p.H[1]) != bits(ref[k].H[1]) ||
              bits(p.H[2]) != bits(ref[k].H[2]) || bits(p.dHdB[0][0]) != bits(ref[k].dHdB[0][0]))
            ++mism;
        }
        bad += mism;
      });
    go = true;
    for (auto& x : hammer) x.join();
    check(bad.load() == 0, "contended evaluation of one law gives the serial bits: " + C.name + " (" +
                               std::to_string(bad.load()) + " wrong)");
  }
}

}  // namespace

int main() {
  const KneeBH knee_a(1000.0, 2.0), knee_b(50.0, 1.8), knee_c(1.0, 1.0);
  const frozen::Knee fknee_a(1000.0, 2.0), fknee_b(50.0, 1.8), fknee_c(1.0, 1.0);
  const TableBH t1(kT1B, kT1H), t2(kT2B, kT2H), t3(kT3B, kT3H);
  const frozen::Table ft1(kT1B, kT1H), ft2(kT2B, kT2H), ft3(kT3B, kT3H);
  const CubicBH cubic(500.0, 1.2);
  // the factory the engines use
  axmp::spec::BHCurve ck, ct;
  ck.model = "knee";
  ck.mu_r = 2000.0;
  ck.B_sat = 1.5;
  ct.model = "table";
  ct.B = kT1B;
  ct.H = kT1H;
  const std::unique_ptr<BHLaw> mk_knee = axmp::make_bh(ck), mk_table = axmp::make_bh(ct);
  const frozen::Knee fmk_knee(2000.0, 1.5);

  std::vector<Case> cases = {
      {"knee(mu_r=1000, B_sat=2 T)", &knee_a, &fknee_a, {2.0}, {2.0}, kInf, "knee", 2.0},
      {"knee(mu_r=50, B_sat=1.8 T)", &knee_b, &fknee_b, {1.8}, {1.8}, kInf, "knee", 1.8},
      {"knee(mu_r=1, B_sat=1 T)", &knee_c, &fknee_c, {1.0}, {}, kInf, "knee", 1.0},
      {"table T1 (origin prepended)", &t1, &ft1, with_origin(kT1B), {3.0}, 3.0, "table", 3.0},
      {"table T2 (from the origin)", &t2, &ft2, kT2B, {1.6}, 1.6, "table", 1.6},
      {"table T3 (one point)", &t3, &ft3, with_origin(kT3B), {1.2}, 1.2, "table", 1.2},
      {"make_bh knee(mu_r=2000, B_sat=1.5 T)", mk_knee.get(), &fmk_knee, {1.5}, {1.5}, kInf, "knee", 1.5},
      {"make_bh table T1", mk_table.get(), &ft1, with_origin(kT1B), {3.0}, 3.0, "table", 3.0},
      {"cubic(mu_i=500, B_k=1.2 T), defined here", &cubic, nullptr, {1.2}, {}, kInf, "", 1.2},
  };
  std::mt19937_64 g(0x6d61676cu);
  for (const Case& C : cases) {
    test_scalar_unchanged(C, g);
    test_vector_is_scalar(C, g);
    test_derivatives(C, g);
    test_out_of_range(C);
  }
  test_base_class();
  test_threads(cases, g);
  std::printf("magnetic law: %lld checks, %d failed (%s comparison with the scalar laws)\n", checks, failures,
              kBitwise ? "bit-for-bit" : "4-ulp");
  return failures == 0 ? 0 : 1;
}
