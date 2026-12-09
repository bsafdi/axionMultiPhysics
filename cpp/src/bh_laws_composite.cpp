// Temperature families and effective curves (bh_laws.hpp).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <functional>

#include "bh_laws.hpp"
#include "model_errors.hpp"

namespace axmp::bhlaws {

namespace {

using units::mu0;
namespace msg = axmp::model::msg;
namespace C = axmp::model::codes;

Error lawerr(const std::string& what, const std::string& where, const std::string& hint, const char* code, const json& details = nullptr) {
  return msg::coded(what, where, hint, code, details);
}

// ---------------------------------------------------------------- the H-driven view of any law
// B(H), dB/dH and the co-energy of a law: closed form where the law has one, otherwise the exact inverse of its H(B) on
// [mu0 h, mu0 h + J] (the magnetization lies between 0 and its supremum) and the Legendre form.
struct HView {
  std::shared_ptr<const BHLaw> law;
  const HDrivenView* closed = nullptr;
  const MagnetizationTableBH* table = nullptr;
  double J = 0;
  explicit HView(std::shared_ptr<const BHLaw> l) : law(std::move(l)) {
    closed = dynamic_cast<const HDrivenView*>(law.get());
    table = dynamic_cast<const MagnetizationTableBH*>(law.get());
    J = J_saturation_T(*law);
  }
  double B(double h) const {
    if (closed) return closed->Bh(h);
    if (table) {
      double b;
      if (table->B_of_H_inside(h, b)) return b;
    }
    if (h == 0) return 0.0;
    if (!(h == h)) return kNaN;
    const BHLaw& L = *law;
    return invert([&](double b) { return L.H(b); }, [&](double b) { return L.dHdB(b); }, h, mu0 * h, mu0 * h + J * (1 + 1e-12) + 1e-300,
                  h / L.nu0());
  }
  double dB(double h) const {
    if (closed) return closed->dBh(h);
    return 1.0 / law->dHdB(B(h));
  }
  void BdB(double h, double& b, double& db) const {
    b = B(h);
    db = closed ? closed->dBh(h) : 1.0 / law->dHdB(b);
  }
  double co(double h) const {
    if (closed) return closed->co(h);
    const double b = B(h);
    return h * b - law->energy(b);
  }
};

// ---------------------------------------------------------------- temperature
class Temperature : public ObjectLaw, public HDrivenView, public SharedInversion {
 public:
  std::vector<std::shared_ptr<const BHLaw>> m;  // the member that is the law, or the two members of the bracket
  std::vector<HView> view;
  std::vector<double> Js;
  int member = -1;
  double th = 0;
  double nu0_mix = 0;

  double Bmix(double h) const { return member >= 0 ? view[0].B(h) : (1 - th) * view[0].B(h) + th * view[1].B(h); }
  double dBmix(double h) const { return member >= 0 ? view[0].dB(h) : (1 - th) * view[0].dB(h) + th * view[1].dB(h); }
  // the H-driven view of the law (the base of an effective curve): the mixture of the members' B(H) and co-energies
  double Bh(double h) const override { return Bmix(h); }
  double dBh(double h) const override { return dBmix(h); }
  double co(double h) const override {
    return member >= 0 ? view[0].co(h) : (1 - th) * view[0].co(h) + th * view[1].co(h);
  }
  double Hinv(double B) const {
    if (B == 0) return 0.0;
    if (!(B == B)) return kNaN;
    // start from the mixture of the members' own H(B): close to the root, so a few steps
    const double x0 = (1 - th) * m[0]->H(B) + th * m[1]->H(B);
    return invert([&](double h) { return Bmix(h); }, [&](double h) { return dBmix(h); }, B, std::max(0.0, (B - Jsat_) / mu0), B / mu0, x0);
  }
  void hgw(double B, unsigned want, double& H_, double& g, double& w) const override {
    if (member >= 0) {
      if (want & 1u) H_ = m[0]->H(B);
      if (want & 2u) g = m[0]->dHdB(B);
      if (want & 4u) w = m[0]->energy(B);
      return;
    }
    const double h = Hinv(B);
    if (want & 1u) H_ = h;
    if (want & 2u) g = 1.0 / dBmix(h);
    if (want & 4u) w = h * B - co(h);
  }
  double H(double B) const override { return member >= 0 ? m[0]->H(B) : Hinv(B); }
  double dHdB(double B) const override { return member >= 0 ? m[0]->dHdB(B) : 1.0 / dBmix(Hinv(B)); }
  double energy(double B) const override {
    if (member >= 0) return m[0]->energy(B);
    const double h = Hinv(B);
    return h * B - co(h);
  }
  void joints(std::vector<double>& B_T) const override {
    if (member >= 0) {
      m[0]->joints(B_T);
      return;
    }
    for (int j = 0; j < 2; ++j) {
      std::vector<double> bj;
      m[j]->joints(bj);
      for (double b : bj)
        if (std::isfinite(b)) B_T.push_back(Bmix(m[j]->H(b)));
    }
  }
};

}  // namespace

std::shared_ptr<const BHLaw> build_temperature(const spec::BHCurve& c) {
  const json& d = c.doc;
  auto L = std::make_shared<Temperature>();
  L->kind_ = c.kind;
  const double T = d.at("at_T_K").get<double>();
  std::vector<double> Ts;
  for (const auto& mc : c.members) Ts.push_back(mc.T_K);
  json det;
  for (size_t k = 0; k < Ts.size(); ++k)
    if (Ts[k] == T) L->member = static_cast<int>(k);
  if (L->member >= 0) {
    const int k = L->member;
    L->m.push_back(law_of(c.members[k]));
    L->view.emplace_back(L->m[0]);
    det = L->m[0]->report().details;
    const json member_details = det;
    L->Jsat_ = J_saturation_T(*L->m[0]);
    L->Bmax_ = L->m[0]->range().B_max_T;
    det["interpolation"] = "member";
    det["member"] = k;
    det["at_T_K"] = T;
    det["members_T_K"] = Ts;
    det["bracket_T_K"] = nullptr;
    det["theta"] = nullptr;
    det["members"] = json::array({member_details});
    det["out_of_range"] = member_details.contains("out_of_range") && member_details.at("out_of_range") == "error" ? "error" : "saturation";
    det["source"] = d.value("source", "");
    L->details_ = det;
    return L;
  }
  int lo = -1;
  for (size_t k = 0; k + 1 < Ts.size(); ++k)
    if (Ts[k] < T && T < Ts[k + 1]) lo = static_cast<int>(k);
  L->th = (T - Ts[lo]) / (Ts[lo + 1] - Ts[lo]);
  json mdet = json::array();
  std::string oor = "saturation";
  for (int j = 0; j < 2; ++j) {
    L->m.push_back(law_of(c.members[lo + j]));
    L->view.emplace_back(L->m.back());
    L->Js.push_back(L->view.back().J);
    const json md = L->m.back()->report().details;
    mdet.push_back(md);
    if (md.contains("out_of_range") && md.at("out_of_range") == "error") oor = "error";
  }
  L->nu0_mix = 1.0 / ((1 - L->th) / L->m[0]->nu0() + L->th / L->m[1]->nu0());
  L->Jsat_ = (1 - L->th) * L->Js[0] + L->th * L->Js[1];
  // the data end: the mixture is beyond its data exactly where a member is
  double Hmin = kInf;
  for (int j = 0; j < 2; ++j)
    if (std::isfinite(L->m[j]->range().B_max_T)) Hmin = std::min(Hmin, L->m[j]->H(L->m[j]->range().B_max_T));
  L->Bmax_ = std::isfinite(Hmin) ? L->Bmix(Hmin) : kInf;
  det = {{"form", "object"}, {"curve", "unknown"}, {"T_K", nullptr}, {"at_T_K", T}, {"source", d.value("source", "")},
         {"out_of_range", oor}, {"cut", nullptr}, {"parameters", json::object()},
         {"members_T_K", Ts}, {"interpolation", "linear_in_T"}, {"member", nullptr}, {"bracket_T_K", {Ts[lo], Ts[lo + 1]}},
         {"theta", L->th}, {"members", mdet}, {"admissibility", {{"result", "by_construction"}}},
         {"energy", {{"kind", "mixture_legendre"}}}, {"J_saturation_source", "mixture"}};
  L->details_ = det;
  return L;
}

// ---------------------------------------------------------------- effective curves
namespace {

// Gauss-Kronrod (7, 15) on [a, b] of an integrand with N (1 or 2) components, f(phi, out): the K15 values and an error
// estimate per component. The estimate is the difference |K15 - G7| of the two rules, which overestimates the error of K15
// by orders of magnitude on a smooth piece, reduced as QUADPACK's qk15 does ((200 |K15 - G7| / resasc)^(3/2) of the integral
// of |f - mean|), and never below the rounding of the sum, 50 eps of the integral of |f|.
template <class F>
void gk15(const F& f, int N, double a, double b, double* value, double* err) {
  static const double xk[8] = {0.991455371120812639, 0.949107912342758525, 0.864864423359769073, 0.741531185599394440,
                               0.586087235467691130, 0.405845151377397167, 0.207784955007898468, 0.0};
  static const double wk[8] = {0.022935322010529225, 0.063092092629978553, 0.104790010322250184, 0.140653259715525919,
                               0.169004726639267903, 0.190350578064785410, 0.204432940075298892, 0.209482141084727828};
  static const double wg[4] = {0.129484966168869693, 0.279705391489276668, 0.381830050505118945, 0.417959183673469388};
  const double c = 0.5 * (a + b), h = 0.5 * (b - a), ah = std::fabs(h);
  double fc[2], f1[7][2], f2[7][2];
  f(c, fc);
  for (int j = 0; j < 7; ++j) {
    f(c - h * xk[j], f1[j]);
    f(c + h * xk[j], f2[j]);
  }
  for (int k = 0; k < N; ++k) {
    double rk = fc[k] * wk[7], rg = fc[k] * wg[3], resabs = std::fabs(fc[k]) * wk[7];
    for (int j = 0; j < 7; ++j) {
      rk += wk[j] * (f1[j][k] + f2[j][k]);
      resabs += wk[j] * (std::fabs(f1[j][k]) + std::fabs(f2[j][k]));
      if (j % 2 == 1) rg += wg[j / 2] * (f1[j][k] + f2[j][k]);
    }
    const double reskh = rk * 0.5;
    double resasc = wk[7] * std::fabs(fc[k] - reskh);
    for (int j = 0; j < 7; ++j) resasc += wk[j] * (std::fabs(f1[j][k] - reskh) + std::fabs(f2[j][k] - reskh));
    value[k] = rk * h;
    resabs *= ah;
    resasc *= ah;
    double e = std::fabs((rk - rg) * h);
    if (resasc != 0.0 && e != 0.0) e = resasc * std::min(1.0, std::pow(200.0 * e / resasc, 1.5));
    err[k] = std::max(50.0 * kEps * resabs, e);
  }
}

// The integrals of the N components of f on [0, pi/2], split at `cuts`: the subinterval with the largest estimate (relative
// to its component's integral) is bisected until, for every component, the sum of the estimates is at most `tol` times the
// integral, at most 2000 subintervals. False: not reached.
template <class F>
bool quadrature(const F& f, int N, const std::vector<double>& cuts, double tol, double* result) {
  struct Piece {
    double a, b, I[2], E[2];
  };
  std::vector<double> pts = {0.0};
  for (double x : cuts)
    if (x > 1e-15 && x < M_PI / 2 - 1e-15) pts.push_back(x);
  pts.push_back(M_PI / 2);
  std::sort(pts.begin(), pts.end());
  std::vector<Piece> p;
  for (size_t i = 0; i + 1 < pts.size(); ++i) {
    if (!(pts[i + 1] > pts[i])) continue;
    Piece q{pts[i], pts[i + 1], {0, 0}, {0, 0}};
    gk15(f, N, q.a, q.b, q.I, q.E);
    p.push_back(q);
  }
  while (true) {
    double sumI[2] = {0, 0}, sumE[2] = {0, 0};
    for (const Piece& q : p)
      for (int k = 0; k < N; ++k) {
        sumI[k] += q.I[k];
        sumE[k] += q.E[k];
      }
    bool done = true;
    for (int k = 0; k < N; ++k) {
      if (!std::isfinite(sumI[k]) || !std::isfinite(sumE[k])) return false;
      if (!(sumE[k] <= tol * std::fabs(sumI[k]) + 1e-300)) done = false;
    }
    if (done) {
      for (int k = 0; k < N; ++k) result[k] = sumI[k];
      return true;
    }
    if (p.size() >= 2000) return false;
    size_t imax = 0;
    double best = -1;
    for (size_t i = 0; i < p.size(); ++i)
      for (int k = 0; k < N; ++k) {
        const double rel = p[i].E[k] / (std::fabs(sumI[k]) + 1e-300);
        if (rel > best) {
          best = rel;
          imax = i;
        }
      }
    const Piece q = p[imax];
    const double mid = 0.5 * (q.a + q.b);
    Piece l{q.a, mid, {0, 0}, {0, 0}}, r{mid, q.b, {0, 0}, {0, 0}};
    gk15(f, N, l.a, l.b, l.I, l.E);
    gk15(f, N, r.a, r.b, r.I, r.E);
    p[imax] = l;
    p.push_back(r);
  }
}

// A C1 cubic Hermite stand-in for a base law whose H(B) is expensive (a mixture, inverted at every call): H, dH/dB and w on
// [0, Bmax] from the exact law's values and slopes at adaptively placed nodes, refined until the cubic's H deviates from
// the law by at most `tol` (relative) at the quarter points of every segment. Used inside the construction of an effective
// curve of sinusoidal B only; nullptr when the refinement does not converge (the law itself is then used).
class HermiteLaw : public BHLaw {
 public:
  std::vector<double> Bn, Hn, gn, En;
  static std::shared_ptr<const BHLaw> make(const BHLaw& law, double Bmax, double tol) {
    auto L = std::make_shared<HermiteLaw>();
    const int N = 64;
    const double Bs = Bmax * 1e-3, send = std::asinh(Bmax / Bs);
    auto node = [&](double sv, bool last) {
      Node n{sv, 0, 0, 0};
      n.B = last ? Bmax : Bs * std::sinh(sv);
      n.H = law.H(n.B);
      n.g = law.dHdB(n.B);
      return n;
    };
    auto herm = [](const Node& a, const Node& c, double B) {
      const double h = c.B - a.B, t = (B - a.B) / h;
      return (1 + 2 * t) * (1 - t) * (1 - t) * a.H + t * (1 - t) * (1 - t) * h * a.g + t * t * (3 - 2 * t) * c.H + t * t * (t - 1) * h * c.g;
    };
    std::vector<Node> out;
    bool failed = false;
    int total = 0;
    std::function<void(const Node&, const Node&, int)> seg = [&](const Node& a, const Node& c, int depth) {
      if (failed) return;
      double dev = 0;
      Node mid{};
      for (double t : {0.25, 0.5, 0.75}) {
        const Node m = node(a.s + t * (c.s - a.s), false);
        if (t == 0.5) mid = m;
        if (!(m.B > a.B && m.B < c.B)) {
          failed = true;
          return;
        }
        dev = std::max(dev, std::fabs(herm(a, c, m.B) - m.H) / m.H);
      }
      if (!(dev <= tol)) {
        if (depth >= 30 || ++total > 20000) {
          failed = true;
          return;
        }
        seg(a, mid, depth + 1);
        seg(mid, c, depth + 1);
        return;
      }
      out.push_back(c);
    };
    std::vector<Node> init = {node(0.0, false)};
    init[0].B = 0.0;
    init[0].H = 0.0;
    init[0].g = law.nu0();
    for (int k = 1; k <= N; ++k) init.push_back(node(send * k / N, k == N));
    out.push_back(init[0]);
    for (int k = 1; k <= N && !failed; ++k) seg(init[k - 1], init[k], 0);
    if (failed) return nullptr;
    for (const Node& n : out) {
      L->Bn.push_back(n.B);
      L->Hn.push_back(n.H);
      L->gn.push_back(n.g);
    }
    L->En.assign(L->Bn.size(), 0.0);
    for (size_t k = 0; k + 1 < L->Bn.size(); ++k) {
      const double h = L->Bn[k + 1] - L->Bn[k];
      L->En[k + 1] = L->En[k] + h * (L->Hn[k] + L->Hn[k + 1]) / 2 + h * h * (L->gn[k] - L->gn[k + 1]) / 12;
    }
    return L;
  }
  int seg(double B) const {
    auto it = std::upper_bound(Bn.begin(), Bn.end(), B);
    return std::clamp(static_cast<int>(it - Bn.begin()) - 1, 0, static_cast<int>(Bn.size()) - 2);
  }
  double H(double B) const override {
    if (B <= 0) return 0.0;
    const int i = seg(B);
    const double h = Bn[i + 1] - Bn[i], t = (B - Bn[i]) / h;
    return (1 + 2 * t) * (1 - t) * (1 - t) * Hn[i] + t * (1 - t) * (1 - t) * h * gn[i] + t * t * (3 - 2 * t) * Hn[i + 1] +
           t * t * (t - 1) * h * gn[i + 1];
  }
  double dHdB(double B) const override {
    if (B <= 0) return gn[0];
    const int i = seg(B);
    const double h = Bn[i + 1] - Bn[i], t = (B - Bn[i]) / h;
    return ((6 * t * t - 6 * t) * Hn[i] + (-6 * t * t + 6 * t) * Hn[i + 1]) / h + (3 * t * t - 4 * t + 1) * gn[i] +
           (3 * t * t - 2 * t) * gn[i + 1];
  }
  double energy(double B) const override {
    if (B <= 0) return 0.0;
    const int i = seg(B);
    const double bm = 0.5 * (Bn[i] + B), h = Bn[i + 1] - Bn[i];
    auto cub = [&](double x) {
      const double t = (x - Bn[i]) / h;
      return (1 + 2 * t) * (1 - t) * (1 - t) * Hn[i] + t * (1 - t) * (1 - t) * h * gn[i] + t * t * (3 - 2 * t) * Hn[i + 1] +
             t * t * (t - 1) * h * gn[i + 1];
    };
    return En[i] + (B - Bn[i]) / 6 * (Hn[i] + 4 * cub(bm) + cub(B));
  }
  LawRange range() const noexcept override {
    LawRange r;
    r.B_max_T = Bn.back();
    return r;
  }
  LawReport report() const override { return LawReport{}; }

 private:
  struct Node {
    double s, B, H, g;
  };
};

struct Node {
  double s, B, H, g;
};

class Effective : public ObjectLaw {
 public:
  std::shared_ptr<const BHLaw> base;
  std::unique_ptr<HView> bv;
  std::string method;
  bool sinH = false;
  double b = 0, Hend = 0;
  std::vector<double> Bn, Hn, gn, En;
  Blend blend;
  double maxdev = 0;
  std::string where;
  std::vector<double> cutX;  // the amplitudes (in the sinusoid's variable) where the base's integrand is not smooth

  std::shared_ptr<const BHLaw> fast;  // the Hermite stand-in of an expensive base (sinusoidal B), or null
  const BHLaw* eb = nullptr;           // the law the phase integrals evaluate: the stand-in or the base
  const SharedInversion* shared = nullptr;  // set when the base shares one inversion for H, dH/dB and w
  void base_hgw(double B, unsigned want, double& H_, double& g, double& w) const {
    if (shared) {
      shared->hgw(B, want, H_, g, w);
      return;
    }
    if (want & 1u) H_ = eb->H(B);
    if (want & 2u) g = eb->dHdB(B);
    if (want & 4u) w = eb->energy(B);
  }
  double bB(double h) const { return bv->B(h); }
  double bdB(double h) const { return bv->dB(h); }
  double bco(double h) const { return bv->co(h); }

  std::vector<double> phases(double X) const {
    std::vector<double> ph;
    for (double x : cutX)
      if (x < X) ph.push_back(std::asin(x / X));
    return ph;
  }
  double qtol = 1e-13;  // the relative tolerance of the phase integrals (looser for a base whose curve is a stored cubic)
  [[noreturn]] void quadrature_failed(double X) const {
    throw lawerr("the effective curve could not be computed to " + msg::jnum(qtol), where,
                 "The base law's integrand is not smooth enough at amplitude " + msg::jnum(X) + " for the quadrature.",
                 C::law_table_invalid, {{"at_amplitude", X}});
  }
  // the integrals over the phase of one or two integrands at amplitude X: f(phi, out)
  template <class F>
  void integ(const F& f, int N, double X, double* out) const {
    if (!quadrature(f, N, phases(X), qtol, out)) quadrature_failed(X);
  }
  // the effective curve Y(X) (H0 -> B_eff for sinusoidal H, B0 -> H_eff for sinusoidal B)
  double Y(double X) const {
    if (X == 0) return 0.0;
    double r;
    if (sinH) {
      if (method == "simple_energy") return 2 * bco(X) / X;
      if (method == "average_energy") {
        integ([&](double ph, double* o) { o[0] = bco(X * std::sin(ph)); }, 1, X, &r);
        return 8 / (M_PI * X) * r;
      }
      integ([&](double ph, double* o) { o[0] = bB(X * std::sin(ph)) * std::sin(ph); }, 1, X, &r);
      return 4 / M_PI * r;
    }
    if (method == "simple_energy") return 2 * eb->energy(X) / X;
    if (method == "average_energy") {
      integ([&](double ph, double* o) { o[0] = eb->energy(X * std::sin(ph)); }, 1, X, &r);
      return 8 / (M_PI * X) * r;
    }
    integ([&](double ph, double* o) { o[0] = eb->H(X * std::sin(ph)) * std::sin(ph); }, 1, X, &r);
    return 4 / M_PI * r;
  }
  // The curve and its slope (the law's dB/dH for sinusoidal H, dH/dB otherwise) at amplitude X, from one pass over the phase.
  void YdY(double X, double& y, double& dy) const {
    if (X == 0) {
      y = 0;
      dy = sinH ? 1.0 / eb->nu0() : eb->nu0();
      return;
    }
    double r[2];
    if (sinH) {
      if (method == "simple_energy") {
        y = 2 * bco(X) / X;
        dy = (2 * bB(X) - y) / X;
        return;
      }
      if (method == "average_energy") {  // the second integral is the slope's
        integ([&](double ph, double* o) { const double s = std::sin(ph), h = X * s; o[0] = bco(h); o[1] = bB(h) * s; }, 2, X, r);
        y = 8 / (M_PI * X) * r[0];
        dy = (8 / M_PI * r[1] - y) / X;
        return;
      }
      integ([&](double ph, double* o) {
        const double s = std::sin(ph);
        double b, db;
        bv->BdB(X * s, b, db);
        o[0] = b * s;
        o[1] = db * s * s;
      }, 2, X, r);
      y = 4 / M_PI * r[0];
      dy = 4 / M_PI * r[1];
      return;
    }
    if (method == "simple_energy") {
      y = 2 * eb->energy(X) / X;
      dy = (2 * eb->H(X) - y) / X;
      return;
    }
    if (method == "average_energy") {
      integ([&](double ph, double* o) {
        const double s = std::sin(ph), b = X * s;
        double H_ = 0, g = 0, w = 0;
        base_hgw(b, 5u, H_, g, w);
        o[0] = w;
        o[1] = H_ * s;
      }, 2, X, r);
      y = 8 / (M_PI * X) * r[0];
      dy = (8 / M_PI * r[1] - y) / X;
      return;
    }
    integ([&](double ph, double* o) {
      const double s = std::sin(ph), b = X * s;
      double H_ = 0, g = 0, w = 0;
      base_hgw(b, 3u, H_, g, w);
      o[0] = H_ * s;
      o[1] = g * s * s;
    }, 2, X, r);
    y = 4 / M_PI * r[0];
    dy = 4 / M_PI * r[1];
  }

  void collect_cuts() {
    std::vector<double> jb;
    base->joints(jb);
    for (double bk : jb)
      if (std::isfinite(bk) && bk > 0) cutX.push_back(sinH ? base->H(bk) : bk);
    // the scale of the base: the field H* where its magnetization reaches half its supremum; the amplitudes at
    // H* 10^(j/2), j = -6..8
    const double Jb = bv->J;
    double lo = 0, hi = Jb > 0 ? Jb : 1.0;
    for (int i = 0; i < 60 && (hi - mu0 * base->H(hi)) < 0.5 * Jb; ++i) hi *= 2;
    for (int i = 0; i < 200; ++i) {
      const double mid = 0.5 * (lo + hi);
      if (mid - mu0 * base->H(mid) > 0.5 * Jb) hi = mid;
      else lo = mid;
    }
    const double Hs = base->H(0.5 * (lo + hi));
    for (int j = -6; j <= 8; ++j) {
      const double h = Hs * std::pow(10.0, 0.5 * j);
      cutX.push_back(sinH ? h : bB(h));
    }
    std::sort(cutX.begin(), cutX.end());
    cutX.erase(std::unique(cutX.begin(), cutX.end()), cutX.end());
  }

  void construct() {
    double Xend = b;
    if (sinH) {
      double lo = 0, hi = b / mu0;
      for (int i = 0; i < 80 && hi - lo > 4 * kEps * hi; ++i) {
        const double mdl = 0.5 * (lo + hi);
        if (Y(mdl) > b) hi = mdl;
        else lo = mdl;
      }
      Hend = 0.5 * (lo + hi);
      Xend = Hend;
    }
    // the scale of the subdivision: where the effective magnetization reaches half its value at the end
    auto Mof = [&](double X) {
      const double y = Y(X);
      return sinH ? y / mu0 - X : X / mu0 - y;
    };
    const double Mh = 0.5 * Mof(Xend);
    double lo = 0, hi = Xend;
    for (int i = 0; i < 80 && hi - lo > 1e-3 * hi; ++i) {  // the scale only sets the subdivision variable: three digits
      const double mdl = 0.5 * (lo + hi);
      if (Mof(mdl) > Mh) hi = mdl;
      else lo = mdl;
    }
    const double Xs = 0.5 * (lo + hi);
    const int N = 64;
    const double send = std::asinh(Xend / Xs);
    auto node = [&](double sv, bool last) {
      const double Xv = last ? Xend : Xs * std::sinh(sv);
      Node n{sv, 0, 0, 0};
      if (Xv == 0) {
        n.g = eb->nu0();
        return n;
      }
      double y, dd;
      YdY(Xv, y, dd);
      if (sinH) {
        n.H = Xv;
        n.B = y;
        n.g = 1.0 / dd;
      } else {
        n.B = Xv;
        n.H = y;
        n.g = dd;
      }
      if (last) n.B = b;
      return n;
    };
    auto herm = [](const Node& a, const Node& c2, double B) {
      const double h = c2.B - a.B, t = (B - a.B) / h;
      return (1 + 2 * t) * (1 - t) * (1 - t) * a.H + t * (1 - t) * (1 - t) * h * a.g + t * t * (3 - 2 * t) * c2.H +
             t * t * (t - 1) * h * c2.g;
    };
    // every node, when it is computed: finite, increasing in B and H after the previous node, slope in (0, nu_vac (1 + 1e-12)]
    auto guard = [&](const Node& a, const Node& c2) {
      const bool ok = std::isfinite(c2.B) && std::isfinite(c2.H) && std::isfinite(c2.g) && c2.B > a.B && c2.H > a.H && c2.g > 0 &&
                      c2.g <= kNuVac * (1 + 1e-12);
      if (!ok) {
        const double at = sinH ? c2.H : c2.B;
        throw lawerr("the effective curve is not admissible at amplitude " + msg::jnum(at) +
                         " (an internal inconsistency of the base law or of this construction)",
                     where, "", C::law_table_invalid, {{"at_amplitude", at}, {"dHdB", c2.g}});
      }
    };
    std::vector<Node> out;
    int total = 0;
    // `premid`: the node at the segment's middle when it is already known (a quarter point of the parent)
    std::function<void(const Node&, const Node&, int, const Node*)> seg = [&](const Node& a, const Node& c2, int depth,
                                                                              const Node* premid) {
      // the derivative bounds of the cubic on the segment (the table's test, with its rounding term)
      const double h = c2.B - a.B, D = (c2.H - a.H) / h;
      const double A3 = 3 * a.g + 3 * c2.g - 6 * D, B3 = -4 * a.g - 2 * c2.g + 6 * D, C3 = a.g;
      double glo = std::min(a.g, c2.g), ghi = std::max(a.g, c2.g);
      if (A3 != 0.0) {
        const double ts = -B3 / (2 * A3);
        if (ts > 0 && ts < 1) {
          const double v = (A3 * ts + B3) * ts + C3;
          glo = std::min(glo, v);
          ghi = std::max(ghi, v);
        }
      }
      const bool bounds_ok = glo >= 0.5 * std::min(a.g, c2.g) && ghi <= kNuVac * (1 + 1e-12 + 16 * kEps * c2.B / h);
      double dev = 0;
      Node mid{}, q1{}, q3{};
      for (double t : {0.25, 0.5, 0.75}) {
        const Node m = t == 0.5 && premid ? *premid : node(a.s + t * (c2.s - a.s), false);
        if (!(t == 0.5 && premid)) {
          guard(a, m);
          guard(m, c2);
        }
        if (t == 0.25) q1 = m;
        else if (t == 0.5) mid = m;
        else q3 = m;
        dev = std::max(dev, std::fabs(herm(a, c2, m.B) - m.H) / m.H);
      }
      ++total;
      if (!(bounds_ok && dev <= 1e-8)) {
        if (depth >= 30 || total > 100000)
          throw lawerr("the effective curve could not be resampled: its cubic cannot follow the curve within the bound", where,
                       "", C::law_table_invalid, {{"at_amplitude", sinH ? c2.H : c2.B}});
        seg(a, mid, depth + 1, &q1);
        seg(mid, c2, depth + 1, &q3);
        return;
      }
      maxdev = std::max(maxdev, dev);
      out.push_back(c2);
    };
    std::vector<Node> init = {node(0.0, false)};
    for (int k = 1; k <= N; ++k) {
      init.push_back(node(send * k / N, k == N));
      guard(init[k - 1], init[k]);
    }
    out.push_back(init[0]);
    for (int k = 1; k <= N; ++k) seg(init[k - 1], init[k], 0, nullptr);
    for (const Node& n : out) {
      Bn.push_back(n.B);
      Hn.push_back(n.H);
      gn.push_back(n.g);
    }
    const size_t NN = Bn.size() - 1;
    En.assign(NN + 1, 0);
    for (size_t k = 0; k < NN; ++k) {
      const double h = Bn[k + 1] - Bn[k];
      En[k + 1] = En[k] + h * (Hn[k] + Hn[k + 1]) / 2 + h * h * (gn[k] - gn[k + 1]) / 12;
    }
    blend.Be = Bn[NN];
    blend.He = Hn[NN];
    blend.ge = gn[NN];
    blend.we = En[NN];
    blend.L = 0.1 * Bn[NN];
    Bmax_ = Bn[NN];
    Jsat_ = blend.J();
  }
  int segment(double B) const {
    auto it = std::upper_bound(Bn.begin(), Bn.end(), B);
    return std::clamp(static_cast<int>(it - Bn.begin()) - 1, 0, static_cast<int>(Bn.size()) - 2);
  }
  double cubic(int i, double B) const {
    const double h = Bn[i + 1] - Bn[i], t = (B - Bn[i]) / h;
    const double h00 = (1 + 2 * t) * (1 - t) * (1 - t), h10 = t * (1 - t) * (1 - t), h01 = t * t * (3 - 2 * t),
                 h11 = t * t * (t - 1);
    return h00 * Hn[i] + h10 * h * gn[i] + h01 * Hn[i + 1] + h11 * h * gn[i + 1];
  }
  double H(double B) const override {
    if (std::isnan(B)) return B;
    if (B <= 0) return 0.0;
    if (B > blend.Be) {
      double h, g, w;
      blend.eval(B, h, g, w);
      return h;
    }
    return cubic(segment(B), B);
  }
  double dHdB(double B) const override {
    if (std::isnan(B)) return B;
    if (B <= 0) return gn[0];
    if (B > blend.Be) {
      double h, g, w;
      blend.eval(B, h, g, w);
      return g;
    }
    const int i = segment(B);
    const double h = Bn[i + 1] - Bn[i], t = (B - Bn[i]) / h;
    const double d00 = 6 * t * t - 6 * t, d10 = 3 * t * t - 4 * t + 1, d01 = -6 * t * t + 6 * t, d11 = 3 * t * t - 2 * t;
    return (d00 * Hn[i] + d01 * Hn[i + 1]) / h + d10 * gn[i] + d11 * gn[i + 1];
  }
  double energy(double B) const override {
    if (std::isnan(B)) return B;
    if (B <= 0) return 0.0;
    if (B > blend.Be) {
      double h, g, w;
      blend.eval(B, h, g, w);
      return w;
    }
    const int i = segment(B);
    const double bm = 0.5 * (Bn[i] + B);
    return En[i] + (B - Bn[i]) / 6 * (Hn[i] + 4 * cubic(i, bm) + cubic(i, B));
  }
  void joints(std::vector<double>& B_T) const override {
    B_T.insert(B_T.end(), Bn.begin(), Bn.end());
    B_T.push_back(blend.Be + blend.L);
  }
};

}  // namespace

std::shared_ptr<const BHLaw> build_effective(const spec::BHCurve& c) {
  const auto t_start = std::chrono::steady_clock::now();
  const json& d = c.doc;
  auto L = std::make_shared<Effective>();
  L->kind_ = c.kind;
  L->where = c.where;
  L->base = law_of(c.members.at(0));
  L->bv = std::make_unique<HView>(L->base);
  L->shared = dynamic_cast<const SharedInversion*>(L->base.get());
  L->eb = L->base.get();
  L->method = d.at("method").get<std::string>();
  L->sinH = d.at("sinusoidal").get<std::string>() == "H";
  L->collect_cuts();
  {  // A stored cubic (a table, or a mixture that holds one) has a jump of its second derivative at each of its hundreds of
     // nodes; resolving every one to 1e-13 costs most of the construction. The cubic follows its interpolant to 1e-8 only,
     // so the phase integrals of such a base are computed to 1e-9, a tenth of the bound of the resampling.
    bool cubic = dynamic_cast<const MagnetizationTableBH*>(L->base.get()) != nullptr;
    if (const auto* t = dynamic_cast<const Temperature*>(L->base.get()))
      for (const auto& mj : t->m) cubic = cubic || dynamic_cast<const MagnetizationTableBH*>(mj.get()) != nullptr;
    if (cubic) L->qtol = 1e-9;
  }
  const double Bm = L->base->range().B_max_T;
  const double bmax = std::isfinite(Bm) ? (L->sinH ? L->Y(L->base->H(Bm)) : Bm) : kInf;
  if (d.contains("range")) {
    L->b = d.at("range").at("B_mag").at(1).get<double>();
    if (std::isfinite(bmax) && L->b > bmax * (1 + 1e-12))
      throw lawerr("the range of the effective curve ends beyond the data of its base law", c.where + "/range/B_mag",
                   "The base law is a continuation beyond its data; an effective curve built on it would hide the extrapolation. "
                   "Give a range up to " + msg::jnum(bmax) + " T at most, or extend the base law's data.",
                   C::law_parameter_invalid,
                   {{"parameter", "range"}, {"value", L->b},
                    {"valid", [&] {
                       char buf[64];
                       std::snprintf(buf, sizeof buf, "%.17g", bmax);
                       return "at most " + std::string(buf) + " T (the effective curve of the base law's data)";
                     }()}});
  } else {
    L->b = bmax;
  }
  L->eb = L->base.get();
  if (!L->sinH && dynamic_cast<const Temperature*>(L->base.get()) && L->qtol > 1e-13) {
    // a mixture of tables is inverted at every call; the phase integrals evaluate a cubic that follows it to 1e-10
    L->fast = HermiteLaw::make(*L->base, L->b, 1e-10);
    if (L->fast) {
      L->eb = L->fast.get();
      L->shared = nullptr;
    }
  }
  L->construct();
  json det = {{"form", "object"}, {"curve", "unknown"}, {"T_K", nullptr}, {"at_T_K", nullptr}, {"source", d.value("source", "")},
              {"out_of_range", d.value("out_of_range", "saturation")}, {"cut", nullptr}, {"parameters", json::object()}};
  det["method"] = L->method;
  det["sinusoidal"] = L->sinH ? "H" : "B";
  det["of_law"] = L->base->report().details;
  det["range_B_T"] = L->b;
  if (L->sinH) det["H_end_A_m"] = L->Hend;
  det["resampling"] = {{"nodes", L->Bn.size()}, {"max_deviation", L->maxdev}, {"bound", 1e-8}, {"check_points_per_segment", 3}};
  det["quadrature"] = {{"rule", "gauss_kronrod_7_15"}, {"relative_tolerance", L->qtol}, {"error_estimate", "quadpack_qk15"}};
  det["continuation"] = {{"kind", "saturation"}, {"B_blend_end_T", L->blend.Be + L->blend.L}, {"J_continued_T", L->Jsat_}};
  json refs = json::array();
  std::string note;
  if (L->method == "first_harmonic") {
    refs.push_back("A. Gelb and W. E. Vander Velde, Multiple-Input Describing Functions and Nonlinear System Design (McGraw-Hill, 1968)");
    note = "an effective curve for time-harmonic amplitude problems; exact for the fundamental in a uniform field; no higher "
           "harmonics, no hysteresis; it tends to (4/pi) Js; range.B_mag is in this effective B";
  } else {
    refs.push_back("G. Paoli, O. Biro and G. Buchgraber, IEEE Trans. Magn. 34 (1998) 2625");
    if (!L->sinH) refs.push_back("sinusoidal B: the dual definition (energy for co-energy)");
    note = "an effective curve for time-harmonic amplitude problems; the energy methods do not reproduce the fundamental; B of a "
           "simple-energy or average-energy curve is an energy-equivalent amplitude, not the peak flux density: it tends to 2 Js, "
           "resp. (8/pi) Js; range.B_mag is in this effective B";
  }
  det["references"] = refs;
  det["note"] = note;
  L->construction_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  det["admissibility"] = {{"result", "by_construction"}};
  det["energy"] = {{"kind", "resampled_cubic"}};
  det["J_saturation_source"] = "continuation";
  L->details_ = det;
  return L;
}

}  // namespace axmp::bhlaws
