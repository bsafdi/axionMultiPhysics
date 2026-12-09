#include "bh_laws.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <map>
#include <mutex>
#include <unordered_map>

#include "axionmultiphysics/field_expr.hpp"
#include "model_errors.hpp"

namespace axmp::bhlaws {

namespace {

using units::mu0;
namespace msg = axmp::model::msg;
namespace C = axmp::model::codes;

Error lawerr(const std::string& what, const std::string& where, const std::string& hint, const char* code, const json& details = nullptr) {
  return msg::coded(what, where, hint, code, details);
}

// ---------------------------------------------------------------- elementary pieces
// S(x) = sinh x - x and N(x) = x cosh x - sinh x as their series (positive terms; |x| < 1).
double S_series(double x) {
  double t = x * x * x / 6.0, s = 0.0;
  for (int k = 1; k <= 12; ++k) {
    s += t;
    t *= x * x / ((2.0 * k + 2) * (2.0 * k + 3));
  }
  return s;
}
double N_series(double x) {
  double p = x * x * x / 6.0, s = 0.0;
  for (int k = 1; k <= 12; ++k) {
    s += 2.0 * k * p;
    p *= x * x / ((2.0 * k + 2) * (2.0 * k + 3));
  }
  return s;
}
// the Langevin function coth x - 1/x, its derivative and its integral ln(sinh x / x), for x >= 0
double Lf(double x) {
  if (x == 0) return 0.0;
  if (x < 1) return N_series(x) / (x * std::sinh(x));
  return 1.0 / std::tanh(x) - 1.0 / x;
}
double dLf(double x) {
  if (x == 0) return 1.0 / 3.0;
  const double sh = std::sinh(x);
  if (x < 1) return S_series(x) * (sh + x) / (x * x * sh * sh);
  return 1.0 / (x * x) - 1.0 / (sh * sh);  // sh = inf for x > 710: the term is 0
}
double Lambda(double x) {
  if (x == 0) return 0.0;
  if (x < 1) return std::log1p(S_series(x) / x);
  return x - std::log(2.0) + std::log1p(-std::exp(-2 * x)) - std::log(x);
}
double lncosh(double x) {
  if (x < 1) {
    const double s = std::sinh(0.5 * x);
    return std::log1p(2 * s * s);
  }
  return x - std::log(2.0) + std::log1p(std::exp(-2 * x));
}
// x - log1p(x), x >= 0
double x_minus_log1p(double x) {
  if (x >= 1) return x - std::log1p(x);
  const double u = x / (2 + x);
  const double br = 1.0 / (1 - u);
  double p = u, s = 0;
  for (int k = 1; k < 200; ++k) {
    const double t = p / (2.0 * k + 1);
    s += t;
    if (t < 1e-17 * (br - s)) break;
    p *= u * u;
  }
  return 2 * u * u * (br - s);
}

// ---------------------------------------------------------------- the sample and the tabulated energy
const double kGLx[8] = {-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
                        0.1834346424956498,  0.5255324099163290,  0.7966664774136267,  0.9602898564975363};
const double kGLw[8] = {0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
                        0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
template <class F>
double gl8(const F& f, double a, double b) {
  const double c = 0.5 * (a + b), h = 0.5 * (b - a);
  double s = 0;
  for (int i = 0; i < 8; ++i) s += kGLw[i] * f(c + h * kGLx[i]);
  return s * h;
}

// 4001 uniform points and 4000 points log-spaced from 1e-8 to 1 of the end, sorted, duplicates removed (8000 points)
std::vector<double> sample_rule(double xe) {
  std::vector<double> v;
  v.reserve(8001);
  for (int i = 0; i <= 4000; ++i) v.push_back(xe * i / 4000.0);
  for (int j = 0; j <= 3999; ++j) v.push_back(xe * std::pow(10.0, -8.0 + 8.0 * j / 3999.0));
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  return v;
}

// W(x) = int_0^x f: the cumulative integral at the sample (8-point Gauss-Legendre per interval, compensated sum), plus
// the rule on the partial interval at each evaluation.
struct EnergyTable {
  std::vector<double> x, W;
  int points = 0;
  void build(const std::function<double(double)>& f, const std::vector<double>& xs, double top) {
    x.clear();
    for (double v : xs)
      if (v < top) x.push_back(v);
    x.push_back(top);
    W.assign(x.size(), 0.0);
    double sum = 0, comp = 0;
    for (size_t j = 0; j + 1 < x.size(); ++j) {
      const double t = gl8(f, x[j], x[j + 1]);
      const double y = sum + t;
      if (std::fabs(sum) >= std::fabs(t)) comp += (sum - y) + t;
      else comp += (t - y) + sum;
      sum = y;
      W[j + 1] = sum + comp;
    }
    points = static_cast<int>(x.size());
  }
  // The expression's table: every value of f at a Gauss node finite, every interval's integral positive.
  void build_checked(const std::function<double(double)>& f, const std::vector<double>& xs, double top, const std::string& pointer) {
    std::vector<double> xx;
    for (double v : xs)
      if (v < top) xx.push_back(v);
    xx.push_back(top);
    for (size_t j = 0; j + 1 < xx.size(); ++j) {
      const double c = 0.5 * (xx[j] + xx[j + 1]), h = 0.5 * (xx[j + 1] - xx[j]);
      double sum = 0;
      for (int i = 0; i < 8; ++i) {
        const double at = c + h * kGLx[i], v = f(at);
        if (!std::isfinite(v))
          throw lawerr("the expression is not finite at " + msg::jnum(at) + " (a point between two sample points)", pointer + "/expr",
                       "The expression must be finite on its whole range; a pole or a branch cut between sample points is refused.",
                       C::law_expression_invalid, {{"at", at}, {"value", std::isnan(v) ? "nan" : (v > 0 ? "inf" : "-inf")}});
        sum += kGLw[i] * v;
      }
      if (!(sum * h > 0))
        throw lawerr("the integral of the expression is not positive on [" + msg::jnum(xx[j]) + ", " + msg::jnum(xx[j + 1]) + "]",
                     pointer + "/expr", "The law must increase with its argument.", C::law_expression_invalid,
                     {{"at", c}, {"value", sum * h}});
    }
    build(f, xs, top);
  }
  double eval(const std::function<double(double)>& f, double X) const {
    auto it = std::upper_bound(x.begin(), x.end(), X);
    size_t k = it == x.begin() ? 0 : static_cast<size_t>(it - x.begin()) - 1;
    if (k >= x.size()) k = x.size() - 1;
    return W[k] + (X > x[k] ? gl8(f, x[k], X) : 0.0);
  }
};

json common_details(const spec::BHCurve& c) {
  const json& d = c.doc;
  return {{"form", "object"},
          {"curve", d.value("curve", "unknown")},
          {"T_K", d.contains("T_K") ? d.at("T_K") : json()},
          {"at_T_K", d.contains("at_T_K") ? d.at("at_T_K") : json()},
          {"source", d.value("source", "")},
          {"out_of_range", nullptr},
          {"cut", nullptr},
          {"parameters", json::object()}};
}

double num(const json& d, const char* k) { return d.at(k).get<double>(); }

std::string finding_text_cut(const std::string& kind, const std::string& material, double Bc) {
  return "the " + kind + " law of material '" + material + "' reaches the vacuum slope at B = " + msg::jnum(Bc) +
         " T (its differential relative permeability falls to 1): it is continued from there with slope 1/mu0 (constant "
         "magnetization)";
}

// ---------------------------------------------------------------- laws given in H: M(H), inverted for H(B)
class HDriven : public ObjectLaw, public SharedInversion {
 public:
  void hgw(double B, unsigned want, double& H_, double& g, double& w) const override {
    const double h = Hinv(B);
    if (want & 1u) H_ = h;
    if (want & 2u) g = 1.0 / dBh(h);
    if (want & 4u) w = h * B - co(h);
  }
  virtual double Bh(double h) const = 0;   // B(H)
  virtual double dBh(double h) const = 0;  // dB/dH
  virtual double co(double h) const = 0;   // the co-energy int_0^H B dh
  double Msup_ = kInf;    // the supremum of M (bracket of the inversion), A/m
  double Htop_ = kInf;    // the largest H of the law's closed form (expressions); beyond it the continuation
  double nu0_hint_ = 1e-3;
  double Hinv(double B) const {
    if (B == 0) return 0.0;
    if (!(B == B)) return kNaN;
    const double hi = std::min(B / mu0, Htop_);
    const double lo = std::isfinite(Msup_) ? std::max(0.0, B / mu0 - Msup_) : 0.0;
    return invert([&](double h) { return Bh(h); }, [&](double h) { return dBh(h); }, B, lo, hi, B * nu0_hint_);
  }
  double H(double B) const override { return Hinv(B); }
  double dHdB(double B) const override { return 1.0 / dBh(Hinv(B)); }
  double energy(double B) const override {
    const double h = Hinv(B);
    return h * B - co(h);
  }
};

// ---------------------------------------------------------------- the five analytic families
class Family : public HDriven, public HDrivenView {
 public:
  enum class Kind { langevin, brillouin, tanh, froehlich_kennelly, arctan };
  Kind fam = Kind::langevin;
  double Ms = 0, a = 0, J = 0, p = 0, q = 0;
  double M(double h) const {
    const double x = h / a;
    if (fam == Kind::langevin) return Ms * Lf(x);
    if (fam == Kind::brillouin) return Ms * (p * Lf(p * x) - q * Lf(q * x));
    if (fam == Kind::tanh) return Ms * std::tanh(x);
    if (fam == Kind::froehlich_kennelly) return Ms * x / (1 + x);
    return 2 * Ms / M_PI * std::atan(x);
  }
  double dM(double h) const {
    const double x = h / a;
    if (fam == Kind::langevin) return Ms / a * dLf(x);
    if (fam == Kind::brillouin) {
      if (q * x < 1.0) return Ms / a * (p * p * dLf(p * x) - q * q * dLf(q * x));
      const double t = q / std::sinh(q * x), u = p / std::sinh(p * x);  // an infinite sinh gives 0
      return Ms / a * ((t - u) * (t + u));
    }
    if (fam == Kind::tanh) {
      const double ch = std::cosh(x);
      return Ms / a / (ch * ch);
    }
    if (fam == Kind::froehlich_kennelly) return Ms / a / ((1 + x) * (1 + x));
    return 2 * Ms / (M_PI * a) / (1 + x * x);
  }
  double Phi(double h) const {
    const double x = h / a;
    if (fam == Kind::langevin) return Ms * a * Lambda(x);
    if (fam == Kind::brillouin) return Ms * a * (Lambda(p * x) - Lambda(q * x));
    if (fam == Kind::tanh) return Ms * a * lncosh(x);
    if (fam == Kind::froehlich_kennelly) return Ms * a * x_minus_log1p(x);
    return 2 * Ms * a / M_PI * (x * std::atan(x) - std::log1p(x * x) / 2);
  }
  double Bh(double h) const override { return mu0 * (h + M(h)); }
  double dBh(double h) const override { return mu0 * (1 + dM(h)); }
  double co(double h) const override { return mu0 * (h * h / 2 + Phi(h)); }
};

std::shared_ptr<const BHLaw> build_family(const spec::BHCurve& c) {
  const json& d = c.doc;
  const std::string& kind = c.kind;
  auto L = std::make_shared<Family>();
  L->fam = kind == "langevin" ? Family::Kind::langevin
           : kind == "brillouin" ? Family::Kind::brillouin
           : kind == "tanh" ? Family::Kind::tanh
           : kind == "froehlich_kennelly" ? Family::Kind::froehlich_kennelly
                                          : Family::Kind::arctan;
  L->kind_ = kind;
  L->Ms = d.contains("Ms_A_m") ? num(d, "Ms_A_m") : num(d, "Js_T") / units::mu0;
  if (kind == "brillouin") {
    L->J = num(d, "J");
    L->p = (2 * L->J + 1) / (2 * L->J);
    L->q = 1 / (2 * L->J);
  }
  if (d.contains("a_A_m")) {
    L->a = num(d, "a_A_m");
  } else {
    const double chi0 = num(d, "mu_r_initial") - 1.0;
    if (kind == "langevin") L->a = L->Ms / (3.0 * chi0);
    else if (kind == "brillouin") L->a = L->Ms * (L->J + 1.0) / (3.0 * L->J * chi0);
    else if (kind == "arctan") L->a = 2.0 * L->Ms / (M_PI * chi0);
    else L->a = L->Ms / chi0;
  }
  L->Msup_ = L->Ms;
  L->Jsat_ = mu0 * L->Ms;
  L->nu0_hint_ = 1.0 / (mu0 * (1 + L->dM(0.0)));
  json given = json::array();
  for (const char* k : {"Ms_A_m", "Js_T", "a_A_m", "mu_r_initial", "J"})
    if (d.contains(k)) given.push_back(k);
  json det = common_details(c);
  det["parameters"] = {{"Ms_A_m", L->Ms}, {"a_A_m", L->a}, {"given", given}};
  if (kind == "brillouin") det["parameters"]["J"] = L->J;
  det["admissibility"] = {{"result", "by_construction"}};
  det["energy"] = {{"kind", "closed_form"}};
  det["J_saturation_source"] = "parameter";
  L->details_ = det;
  return L;
}

// ---------------------------------------------------------------- laws given as H(B): a cut, then slope 1/mu0
class BDriven : public ObjectLaw {
 public:
  virtual double Hin(double B) const = 0;
  virtual double gin(double B) const = 0;
  virtual double win(double B) const = 0;
  double Bc_ = kInf;  // the cut
  Blend blend_;       // beyond the end of the closed form, when there is no cut
  double Hc_ = 0, wc_ = 0;
  double H(double B) const override {
    if (B > Bc_) return Hc_ + kNuVac * (B - Bc_);
    if (B > blend_.Be) {
      double h, g, w;
      blend_.eval(B, h, g, w);
      return h;
    }
    return Hin(B);
  }
  double dHdB(double B) const override {
    if (B > Bc_) return kNuVac;
    if (B > blend_.Be) {
      double h, g, w;
      blend_.eval(B, h, g, w);
      return g;
    }
    return gin(B);
  }
  double energy(double B) const override {
    if (B > Bc_) {
      const double d = B - Bc_;
      return wc_ + Hc_ * d + kNuVac * d * d / 2;
    }
    if (B > blend_.Be) {
      double h, g, w;
      blend_.eval(B, h, g, w);
      return w;
    }
    return win(B);
  }
  void set_cut(double Bc) {
    Bc_ = Bc;
    Hc_ = Hin(Bc);
    wc_ = win(Bc);
    Jsat_ = Bc - mu0 * Hc_;
    details_["cut"] = {{"B_T", Bc}, {"H_A_m", Hc_}, {"J_T", Jsat_}};
  }
  void joints(std::vector<double>& B_T) const override {
    if (std::isfinite(Bc_)) B_T.push_back(Bc_);
    if (std::isfinite(blend_.Be)) {
      B_T.push_back(blend_.Be);
      B_T.push_back(blend_.Be + blend_.L);
    }
  }
};

class Brauer : public BDriven {
 public:
  double k1 = 0, k2 = 0, k3 = 0;
  double Hin(double B) const override { return B * (k1 * std::exp(k2 * B * B) + k3); }
  double gin(double B) const override { return k1 * std::exp(k2 * B * B) * (1 + 2 * k2 * B * B) + k3; }
  double win(double B) const override { return k1 * std::expm1(k2 * B * B) / (2 * k2) + k3 * B * B / 2; }
};

class Marrocco : public BDriven {
 public:
  double al = 0, tau = 0, cc = 0, e = 0;
  EnergyTable tab;
  double y(double B) const {
    const double x = std::pow(B * B, al);
    return x / (x + tau);
  }
  double Hin(double B) const override { return B * kNuVac * (e + (cc - e) * y(B)); }
  double gin(double B) const override {
    const double yy = y(B);
    return kNuVac * (e + (cc - e) * (yy + 2 * al * yy * (1 - yy)));
  }
  double win(double B) const override { return tab.eval([this](double b) { return Hin(b); }, B); }
};

class SmoothKnee : public BDriven {
 public:
  double nui = 0, Bs = 0, d = 0, B1 = 0, B2 = 0;
  double Hin(double B) const override {
    if (B <= B1) return nui * B;
    if (B <= B2) return nui * B + (kNuVac - nui) * (B - B1) * (B - B1) / (4 * d);
    return nui * Bs + kNuVac * (B - Bs);
  }
  double gin(double B) const override {
    if (B <= B1) return nui;
    if (B <= B2) return nui + (kNuVac - nui) * (B - B1) / (2 * d);
    return kNuVac;
  }
  double win(double B) const override {
    if (B <= B1) return nui * B * B / 2;
    const double w1 = nui * B1 * B1 / 2;
    if (B <= B2) {
      const double t = B - B1;
      return w1 + nui * (B * B - B1 * B1) / 2 + (kNuVac - nui) * t * t * t / (12 * d);
    }
    const double t = 2 * d;
    const double w2 = w1 + nui * (B2 * B2 - B1 * B1) / 2 + (kNuVac - nui) * t * t * t / (12 * d);
    const double H2 = Hin(B2), u = B - B2;
    return w2 + H2 * u + kNuVac * u * u / 2;
  }
  void joints(std::vector<double>& B_T) const override {
    B_T.push_back(B1);
    B_T.push_back(B2);
  }
};

// the object form of the legacy knee: the same arithmetic
class KneeObj : public ObjectLaw {
 public:
  KneeObj(double mur, double Bs) : k(mur, Bs), Bs_(Bs) {}
  KneeBH k;
  double Bs_;
  double H(double B) const override { return k.H(B); }
  double dHdB(double B) const override { return k.dHdB(B); }
  double energy(double B) const override { return k.energy(B); }
  void joints(std::vector<double>& B_T) const override { B_T.push_back(Bs_); }
};

std::string cut_finding_text(const spec::BHCurve& c, double Bc) { return finding_text_cut(c.kind, material_of(c.where), Bc); }

std::shared_ptr<const BHLaw> build_brauer(const spec::BHCurve& c, std::vector<Error>& warns) {
  const json& d = c.doc;
  auto L = std::make_shared<Brauer>();
  L->kind_ = c.kind;
  L->k1 = num(d, "k1_m_H");
  L->k2 = num(d, "k2_1_T2");
  L->k3 = num(d, "k3_m_H");
  // the cut: the B where H' = 1/mu0, in u = B^2 (H' increases without bound)
  const double uhi = std::log((kNuVac - L->k3) / L->k1) / L->k2;
  const double uc = invert([&](double u) { return L->gin(std::sqrt(u)); },
                           [&](double u) { return L->k1 * std::exp(L->k2 * u) * (L->k2 * (1 + 2 * L->k2 * u) + 2 * L->k2); },
                           kNuVac, 0.0, uhi, uhi);
  json det = common_details(c);
  det["parameters"] = {{"k1_m_H", L->k1}, {"k2_1_T2", L->k2}, {"k3_m_H", L->k3}};
  det["energy"] = {{"kind", "closed_form"}};
  det["J_saturation_source"] = "cut";
  L->details_ = det;
  L->set_cut(std::sqrt(uc));
  L->details_["admissibility"] = {{"result", "enforced_by_cut"}, {"cut_B_T", L->Bc_}};
  warns.push_back(lawerr(cut_finding_text(c, L->Bc_), c.where,
                         "The law's own differential permeability would fall below that of vacuum beyond this field; the "
                         "continuation holds the magnetization constant.",
                         C::law_continued, {{"cut_B_T", L->Bc_}, {"cut_H_A_m", L->Hc_}, {"J_cut_T", L->Jsat_}}));
  return L;
}

std::shared_ptr<const BHLaw> build_marrocco(const spec::BHCurve& c, std::vector<Error>& warns) {
  const json& d = c.doc;
  auto L = std::make_shared<Marrocco>();
  L->kind_ = c.kind;
  L->al = num(d, "alpha");
  L->tau = num(d, "tau");
  L->cc = num(d, "c");
  L->e = num(d, "epsilon");
  // the cut: the smallest root in (0, 1) of 2 alpha (c - eps) y^2 - (1 + 2 alpha)(c - eps) y + (1 - eps) = 0, in the stable form
  const double A = 2 * L->al * (L->cc - L->e), Bq = (1 + 2 * L->al) * (L->cc - L->e), Cc = 1 - L->e;
  const double yc = 2 * Cc / (Bq + std::sqrt(Bq * Bq - 4 * A * Cc));
  const double Bc = std::pow(L->tau * yc / (1 - yc), 1.0 / (2 * L->al));
  L->tab.build([&](double b) { return L->Hin(b); }, sample_rule(Bc), Bc);
  json det = common_details(c);
  det["parameters"] = {{"alpha", L->al}, {"tau", L->tau}, {"c", L->cc}, {"epsilon", L->e}};
  det["energy"] = {{"kind", "tabulated"}, {"rule", "gauss_legendre_8"}, {"points", L->tab.points}};
  det["J_saturation_source"] = "cut";
  L->details_ = det;
  L->set_cut(Bc);
  L->details_["admissibility"] = {{"result", "enforced_by_cut"}, {"cut_B_T", Bc}};
  warns.push_back(lawerr(cut_finding_text(c, Bc), c.where,
                         "The law's own differential permeability would fall below that of vacuum beyond this field; the "
                         "continuation holds the magnetization constant.",
                         C::law_continued, {{"cut_B_T", Bc}, {"cut_H_A_m", L->Hc_}, {"J_cut_T", L->Jsat_}}));
  return L;
}

std::shared_ptr<const BHLaw> build_smooth_knee(const spec::BHCurve& c) {
  const json& d = c.doc;
  auto L = std::make_shared<SmoothKnee>();
  L->kind_ = c.kind;
  const double mur = num(d, "mu_r");
  L->Bs = num(d, "B_sat_T");
  L->d = d.contains("knee_width_T") ? num(d, "knee_width_T") : 0.05 * L->Bs;
  L->nui = 1.0 / (mu0 * mur);
  L->B1 = L->Bs - L->d;
  L->B2 = L->Bs + L->d;
  L->Jsat_ = L->Bs * (1 - 1 / mur);
  json det = common_details(c);
  det["parameters"] = {{"mu_r", mur}, {"B_sat_T", L->Bs}, {"knee_width_T", L->d}};
  det["admissibility"] = {{"result", "by_construction"}};
  det["energy"] = {{"kind", "closed_form"}};
  det["J_saturation_source"] = "closed_form";
  L->details_ = det;
  return L;
}

std::shared_ptr<const BHLaw> build_knee(const spec::BHCurve& c) {
  const json& d = c.doc;
  const double mur = num(d, "mu_r"), Bs = num(d, "B_sat_T");
  auto L = std::make_shared<KneeObj>(mur, Bs);
  L->kind_ = c.kind;
  json det = common_details(c);
  det["parameters"] = {{"mu_r", mur}, {"B_sat_T", Bs}};
  det["admissibility"] = {{"result", "by_construction"}};
  det["energy"] = {{"kind", "closed_form"}};
  det["J_saturation_source"] = "closed_form";
  det["allow_c0"] = d.value("allow_c0", false);
  L->details_ = det;
  L->Jsat_ = Bs * (1 - 1 / mur);
  return L;
}

// ---------------------------------------------------------------- expression laws
class ExprB : public BDriven {
 public:
  std::unique_ptr<FieldExpr> f;
  bool nu = false;
  double f0 = 0;
  EnergyTable tab;
  double Hin(double B) const override {
    const double v = f->eval(&B);
    return nu ? B * v : v - f0;
  }
  double gin(double B) const override { return nu ? f->eval(&B) + B * f->eval_d(&B, 0) : f->eval_d(&B, 0); }
  double win(double B) const override { return tab.eval([this](double b) { return Hin(b); }, B); }
};

class ExprH : public HDriven {
 public:
  std::unique_ptr<FieldExpr> f;
  bool givesB = false;
  double f0 = 0;
  EnergyTable tab;
  bool cut = false;
  double Mc = 0;
  Blend blend;
  double Btop_ = kInf, wtop = 0;
  void hgw(double B, unsigned want, double& H_, double& g, double& w) const override {
    if (B > Btop_) {  // the continuation is not given in H
      if (want & 1u) H_ = H(B);
      if (want & 2u) g = dHdB(B);
      if (want & 4u) w = energy(B);
      return;
    }
    HDriven::hgw(B, want, H_, g, w);
  }
  double Bh(double h) const override {
    const double v = f->eval(&h);
    return givesB ? v - f0 : mu0 * (h + v - f0);
  }
  double dBh(double h) const override {
    const double d = f->eval_d(&h, 0);
    return givesB ? d : mu0 * (1 + d);
  }
  double co(double h) const override { return tab.eval([this](double x) { return Bh(x); }, h); }
  double H(double B) const override {
    if (B > Btop_) {
      if (cut) return B / mu0 - Mc;
      double h, g, w;
      blend.eval(B, h, g, w);
      return h;
    }
    return Hinv(B);
  }
  double dHdB(double B) const override {
    if (B > Btop_) {
      if (cut) return kNuVac;
      double h, g, w;
      blend.eval(B, h, g, w);
      return g;
    }
    return 1.0 / dBh(Hinv(B));
  }
  double energy(double B) const override {
    if (B > Btop_) {
      if (cut) {
        const double d = B - Btop_;
        return wtop + Htop_ * d + kNuVac * d * d / 2;
      }
      double h, g, w;
      blend.eval(B, h, g, w);
      return w;
    }
    const double h = Hinv(B);
    return h * B - co(h);
  }
  void joints(std::vector<double>& B_T) const override {
    B_T.push_back(Btop_);
    if (!cut) B_T.push_back(Btop_ + blend.L);
  }
};

std::string nonfinite_word(double v) { return std::isnan(v) ? "nan" : (v > 0 ? "inf" : "-inf"); }

std::shared_ptr<const BHLaw> build_expression(const spec::BHCurve& c, std::vector<Error>& warns) {
  const json& d = c.doc;
  const std::string& P = c.where;
  const std::string field = d.at("of").at(0).get<std::string>(), gives = d.at("gives").get<std::string>();
  const double xe = d.at("range").at(field).at(1).get<double>();
  auto fx = std::make_unique<FieldExpr>(FieldExpr::compile(d.at("expr").get<std::string>(), c.params, {field}, P + "/expr",
                                                           "the field '{name}' that this law reads"));
  const std::vector<double> xs = sample_rule(xe);
  // the expression must be finite on its whole declared range, value and derivative, even beyond a later cut
  double fmax = 0;
  for (double x : xs) {
    const double v = fx->eval(&x), dv = fx->eval_d(&x, 0);
    if (!std::isfinite(v) || !std::isfinite(dv)) {
      const double bad = std::isfinite(v) ? dv : v;
      throw lawerr("the expression is not finite at " + field + " = " + msg::jnum(x), P + "/expr",
                   "The expression and its derivative must be finite on the whole range; narrow the range or change the expression.",
                   C::law_expression_invalid, {{"at", x}, {"value", nonfinite_word(bad)}});
    }
    fmax = std::max(fmax, std::fabs(v));
  }
  const double zero = 0.0;
  const double f0 = fx->eval(&zero);
  if (gives != "nu_m_H" && std::fabs(f0) > 1e-12 * fmax)
    throw lawerr("the expression does not pass through the origin (a soft-magnetic law has H = 0 at B = 0; remanence is not "
                 "modelled by a single-valued soft law)",
                 P + "/expr", "Subtract its value at the origin, or start the expression at zero.", C::law_expression_invalid,
                 {{"value_at_0", f0}});
  json adm = {{"result", "sampled"}, {"points", static_cast<int>(xs.size())}, {"uniform_spacing", xe / 4000},
              {"log_points_per_decade", 500}, {"log_from", 1e-8 * xe}, {"cut_B_T", nullptr}};
  json det = common_details(c);
  det["parameters"] = d.value("parameters", json::object());
  det["out_of_range"] = d.value("out_of_range", "saturation");
  det["energy"] = {{"kind", "tabulated"}, {"rule", "gauss_legendre_8"}};
  det["of"] = field;
  det["gives"] = gives;
  det["expr"] = d.at("expr");
  det["range"] = d.at("range");
  det["check"] = "sampled";
  det["sample"] = {{"points", static_cast<int>(xs.size())}, {"uniform_spacing", xe / 4000}, {"log_points_per_decade", 500},
                   {"log_from", 1e-8 * xe}};
  if (field == "B_mag") {
    auto L = std::make_shared<ExprB>();
    L->kind_ = c.kind;
    L->nu = gives == "nu_m_H";
    L->f0 = L->nu ? 0.0 : f0;
    L->f = std::move(fx);
    double prev = 0, xc = -1;
    for (double x : xs) {
      const double g = L->gin(x);
      if (g <= 0)
        throw lawerr("the expression's H decreases (or is flat) at B = " + msg::jnum(x) + " T", P + "/expr",
                     "A B-H law must have H increasing with B; check the expression.", C::law_not_monotone,
                     {{"of", field}, {"at", x}, {"dHdB", g}});
      if (g > kNuVac) {
        if (x == 0)
          throw lawerr("the expression law is less permeable than vacuum at the origin", P,
                       "The initial slope dH/dB must be below 1/mu0 = " + msg::jnum(kNuVac) + " A/(m T).", C::law_below_vacuum,
                       {{"initial_dHdB", g}, {"nu_vac", kNuVac}});
        double lo = prev, hi = x;
        for (int i = 0; i < 200 && hi - lo > 4 * kEps * x; ++i) {
          const double m = 0.5 * (lo + hi);
          if (L->gin(m) > kNuVac) hi = m;
          else lo = m;
        }
        xc = lo;
        break;
      }
      prev = x;
    }
    const double top = xc >= 0 ? xc : xe;
    L->tab.build_checked([&](double b) { return L->Hin(b); }, xs, top, P);
    det["energy"]["points"] = L->tab.points;
    L->Bmax_ = xe;
    det["admissibility"] = adm;
    L->details_ = det;
    if (xc >= 0) {
      L->set_cut(xc);
      L->details_["admissibility"]["cut_B_T"] = xc;
      L->details_["J_saturation_source"] = "cut";
      warns.push_back(lawerr(cut_finding_text(c, xc), P,
                             "The expression's differential permeability falls to that of vacuum here; the continuation holds the "
                             "magnetization constant.",
                             C::law_continued, {{"cut_B_T", xc}, {"cut_H_A_m", L->Hc_}, {"J_cut_T", L->Jsat_}, {"of", field}, {"cut_at", xc}}));
    } else {
      L->blend_.Be = xe;
      L->blend_.He = L->Hin(xe);
      L->blend_.ge = L->gin(xe);
      L->blend_.we = L->win(xe);
      L->blend_.L = 0.1 * xe;
      L->Jsat_ = L->blend_.J();
      L->details_["J_saturation_source"] = "continuation";
      L->details_["continuation"] = {{"kind", "saturation"}, {"B_blend_end_T", L->blend_.Be + L->blend_.L}, {"J_continued_T", L->Jsat_}};
    }
    return L;
  }
  // H-driven
  auto L = std::make_shared<ExprH>();
  L->kind_ = c.kind;
  L->givesB = gives == "B_T";
  L->f0 = f0;
  L->f = std::move(fx);
  double prev = 0, xc = -1;
  for (double x : xs) {
    const double g = L->dBh(x);
    if (g <= 0)
      throw lawerr("the expression's B decreases (or is flat) at H = " + msg::jnum(x) + " A/m", P + "/expr",
                   "A B-H law must have B increasing with H; check the expression.", C::law_not_monotone,
                   {{"of", field}, {"at", x}, {"dBdH", g}});
    if (g < mu0) {
      if (x == 0)
        throw lawerr("the expression law is less permeable than vacuum at the origin", P,
                     "The initial slope dB/dH must be above mu0.", C::law_below_vacuum, {{"initial_dBdH", g}, {"mu0", mu0}});
      double lo = prev, hi = x;
      for (int i = 0; i < 200 && hi - lo > 4 * kEps * x; ++i) {
        const double m = 0.5 * (lo + hi);
        if (L->dBh(m) < mu0) hi = m;
        else lo = m;
      }
      xc = lo;
      break;
    }
    prev = x;
  }
  const double Htop = xc >= 0 ? xc : xe;
  L->tab.build_checked([&](double h) { return L->Bh(h); }, xs, Htop, P);
  det["energy"]["points"] = L->tab.points;
  L->Htop_ = Htop;
  L->Btop_ = L->Bh(Htop);
  L->nu0_hint_ = 1.0 / L->dBh(0.0);
  L->wtop = Htop * L->Btop_ - L->co(Htop);
  det["admissibility"] = adm;
  L->details_ = det;
  if (xc >= 0) {
    L->cut = true;
    L->Mc = L->Btop_ / mu0 - Htop;
    L->Jsat_ = L->Btop_ - mu0 * Htop;
    L->Bmax_ = mu0 * (xe + L->Mc);
    L->details_["cut"] = {{"B_T", L->Btop_}, {"H_A_m", Htop}, {"J_T", L->Jsat_}};
    L->details_["admissibility"]["cut_B_T"] = L->Btop_;
    L->details_["J_saturation_source"] = "cut";
    warns.push_back(lawerr(cut_finding_text(c, L->Btop_), P,
                           "The expression's differential permeability falls to that of vacuum here; the continuation holds the "
                           "magnetization constant.",
                           C::law_continued,
                           {{"cut_B_T", L->Btop_}, {"cut_H_A_m", Htop}, {"J_cut_T", L->Jsat_}, {"of", field}, {"cut_at", Htop}}));
  } else {
    L->Bmax_ = L->Btop_;
    L->blend.Be = L->Btop_;
    L->blend.He = Htop;
    L->blend.ge = 1.0 / L->dBh(Htop);
    L->blend.we = L->wtop;
    L->blend.L = 0.1 * L->Btop_;
    L->Jsat_ = L->blend.J();
    L->details_["J_saturation_source"] = "continuation";
    L->details_["continuation"] = {{"kind", "saturation"}, {"B_blend_end_T", L->blend.Be + L->blend.L}, {"J_continued_T", L->Jsat_}};
  }
  return L;
}

// ---------------------------------------------------------------- the view
class SharedView final : public BHLaw {
 public:
  explicit SharedView(std::shared_ptr<const BHLaw> p) : p_(std::move(p)) {}
  double H(double B) const override { return p_->H(B); }
  double dHdB(double B) const override { return p_->dHdB(B); }
  double energy(double B) const override { return p_->energy(B); }
  LawRange range() const noexcept override { return p_->range(); }
  LawReport report() const override { return p_->report(); }
  void joints(std::vector<double>& B_T) const override { p_->joints(B_T); }

 private:
  std::shared_ptr<const BHLaw> p_;
};

}  // namespace

std::string material_of(const std::string& where) {
  const std::string pre = "/materials/";
  if (where.compare(0, pre.size(), pre) != 0) return "";
  const size_t e = where.find('/', pre.size());
  return where.substr(pre.size(), e == std::string::npos ? std::string::npos : e - pre.size());
}

LawReport ObjectLaw::report() const {
  LawReport r;
  r.kind = kind_;
  r.isotropic = true;
  r.symmetric_tangent = true;
  r.range = range();
  r.details = details_;
  r.details["mu_r_initial"] = 1.0 / (mu0 * nu0());
  r.details["J_saturation_T"] = Jsat_;
  return r;
}

std::unique_ptr<BHLaw> view(std::shared_ptr<const BHLaw> law) { return std::make_unique<SharedView>(std::move(law)); }

std::shared_ptr<const BHLaw> law_of(const spec::BHCurve& c) {
  if (c.law) return c.law;
  return std::shared_ptr<const BHLaw>(make_bh(c));
}

std::pair<double, std::string> saturation_polarization(const LawReport& rep) {
  const json& d = rep.details;
  if (d.contains("J_saturation_T") && d.at("J_saturation_T").is_number())
    return {d.at("J_saturation_T").get<double>(), d.value("J_saturation_source", std::string("given"))};
  const std::string form = d.value("form", std::string("object"));
  if (form == "legacy" && rep.kind == "knee") {  // H = B/(mu0 mu_r) up to B_sat, then slope 1/mu0
    const double mur = d.at("mu_r").get<double>(), Bs = d.at("B_sat_T").get<double>();
    return {Bs * (1.0 - 1.0 / mur), "closed_form"};
  }
  if (form == "legacy" && rep.kind == "table")  // slope 1/mu0 beyond the last row: J = B_N - mu0 H_N
    return {d.at("B_last_T").get<double>() - mu0 * d.at("H_last_A_per_m").get<double>(), "continuation"};
  if (d.contains("continuation") && d.at("continuation").is_object()) {
    const json& c = d.at("continuation");
    if (c.value("kind", std::string()) == "approach_to_saturation")
      return {mu0 * c.at("Ms_A_m").get<double>(), c.value("Ms_source", std::string("fitted"))};
    if (c.contains("J_continued_T")) return {c.at("J_continued_T").get<double>(), "continuation"};
  }
  return {kNaN, "unknown"};
}

double J_saturation_T(const BHLaw& L) { return saturation_polarization(L.report()).first; }

namespace {

// ---------------------------------------------------------------- the cache of constructed laws
// A law is a pure function of its inputs, and constructing some (an effective curve, a mixture of tables) costs seconds;
// the same document is parsed again by validate then solve, by the COMSOL export (once per iron material) and by every
// perturbation of another parameter. The key is a canonical text of every input of the construction (the JSON pointer,
// the kind, the law's own keys, the expression parameters, the members recursively, and for a table every field the table
// is built from); the values are immutable, shared, and held in a bounded least-recently-used list.
void key_of(const spec::BHCurve& c, std::string& out) {
  char buf[40];
  auto num = [&](double x) {
    std::snprintf(buf, sizeof buf, "%.17g", x);
    out += buf;
    out += ',';
  };
  out += '(';
  out += c.where + '|' + c.kind + '|' + c.model + '|' + c.input + '|' + c.out_of_range + '|' + c.curve + '|' + c.source + '|';
  out += c.doc.dump() + '|';
  out += c.below_vacuum.dump() + '|';
  num(c.mu_r);
  num(c.B_sat);
  num(c.Ms_A_m);
  num(c.T_K);
  num(c.at_T_K);
  num(c.data_end_T);
  out += std::to_string(c.user_rows) + (c.origin_added ? 'o' : 'n') + (c.object ? 'O' : 'L') + '|';
  for (double x : c.rows_H) num(x);
  out += '|';
  for (double x : c.rows_M) num(x);
  out += '|';
  for (const auto& kv : c.params) {
    out += kv.first + '=';
    num(kv.second);
  }
  for (const spec::BHCurve& m : c.members) key_of(m, out);
  out += ')';
}

struct CacheEntry {
  std::shared_ptr<const BHLaw> law;
  std::vector<Error> warnings;
};
constexpr size_t kCacheSize = 64;
std::mutex g_cache_mutex;
std::list<std::pair<std::string, CacheEntry>> g_cache_list;  // most recently used first
std::unordered_map<std::string, std::list<std::pair<std::string, CacheEntry>>::iterator> g_cache_index;

bool cache_find(const std::string& key, CacheEntry& out) {
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  auto it = g_cache_index.find(key);
  if (it == g_cache_index.end()) return false;
  g_cache_list.splice(g_cache_list.begin(), g_cache_list, it->second);
  out = it->second->second;
  return true;
}
void cache_store(const std::string& key, CacheEntry entry) {
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  if (g_cache_index.count(key)) return;
  g_cache_list.emplace_front(key, std::move(entry));
  g_cache_index[key] = g_cache_list.begin();
  while (g_cache_list.size() > kCacheSize) {
    g_cache_index.erase(g_cache_list.back().first);
    g_cache_list.pop_back();
  }
}

std::shared_ptr<const BHLaw> build_uncached(const spec::BHCurve& c, std::vector<Error>& warns);

}  // namespace

std::shared_ptr<const BHLaw> build(const spec::BHCurve& c, std::vector<Error>& warns) {
  std::string key;
  key_of(c, key);
  CacheEntry hit;
  if (cache_find(key, hit)) {
    for (const Error& w : hit.warnings) warns.push_back(w);
    return hit.law;
  }
  std::vector<Error> own;
  std::shared_ptr<const BHLaw> law = build_uncached(c, own);
  // the construction time is in the finding only: the report and the summary of a law are deterministic
  if (const auto* ol = dynamic_cast<const ObjectLaw*>(law.get()); ol && ol->construction_s_ >= 0.0) {
    const double secs = ol->construction_s_;
    double budget = kConstructionBudgetSeconds;
    if (const char* e = std::getenv("AXMP_LAW_CONSTRUCTION_BUDGET_S")) budget = std::atof(e);  // a test-only threshold
    if (secs > budget)
      own.push_back(lawerr("the construction of the " + c.kind + " law took " + msg::jnum(secs) + " s (the budget is " +
                               msg::jnum(budget) + " s); every parse of this document that is not cached pays it again",
                           c.where,
                           "A base law that is a table or a temperature family of tables is the expensive case: thin the table, or "
                           "use a closed-form base for the effective curve.",
                           C::law_construction_slow, {{"construction_seconds", secs}, {"budget_seconds", budget}}));
  }
  cache_store(key, CacheEntry{law, own});
  for (const Error& w : own) warns.push_back(w);
  return law;
}

namespace {
std::shared_ptr<const BHLaw> build_uncached(const spec::BHCurve& c, std::vector<Error>& warns) {
  const std::string& k = c.kind;
  if (k == "langevin" || k == "brillouin" || k == "tanh" || k == "froehlich_kennelly" || k == "arctan") return build_family(c);
  if (k == "brauer") return build_brauer(c, warns);
  if (k == "marrocco") return build_marrocco(c, warns);
  if (k == "smooth_knee") return build_smooth_knee(c);
  if (k == "knee") return build_knee(c);
  if (k == "expression") return build_expression(c, warns);
  if (k == "temperature") return build_temperature(c);
  if (k == "effective") return build_effective(c);
  throw Error("unknown law '" + k + "'", c.where);
}
}  // namespace

}  // namespace axmp::bhlaws
