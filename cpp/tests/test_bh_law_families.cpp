// The analytic, expression, temperature and effective B-H laws ("bh": {"law": "langevin" | "brillouin" | "tanh" |
// "froehlich_kennelly" | "arctan" | "brauer" | "marrocco" | "smooth_knee" | "knee" | "expression" | "temperature" |
// "effective", ...}), read by the design parser and built by make_bh, checked against an independent reference and
// against their own consistency:
//   1. against tests/reference/bh_law_families_reference.py (50-digit closed forms, root finding and quadrature; its
//      output cpp/tests/data/bh_law_families_reference.json): H(B), dH/dB and w(B) at 40 flux densities per law (16 per
//      effective curve) from 1e-6 of the law's scale to three times it, inside, at and beyond the cut or the range; the
//      initial and saturation values, the cut, the range end, the parse-time findings;
//      tolerances: laws inverted from B(H): 32 eps (1 + cond) in H, cond = d ln H / d ln B (no double-precision
//      inversion does better), max(1e-11, 64 eps (1 + cond)(1 + |d ln g/d ln H|)) in dH/dB, 1e-12 (1 + H B / w) in w;
//      laws given as H(B): 1e-12; the resampled
//      effective curves: 3e-8 in H (the resampling bound 1e-8 at three check points per segment, times 3);
//   2. Material::mu_r of every law is 1/(mu0 nu0()) bit for bit, and the report's mu_r_initial is that number;
//   3. admissibility: 0 < dH/dB <= 1/mu0 everywhere (1e-12 for rounding; 1e-9 on resampled cubics with flat
//      segments), H and w strictly increasing, from 1e-10 of the scale to three times it, and on a grid logarithmic in H;
//   4. one law: H(b) - H(0) is the integral of dH/dB and w(b) - w(0) the integral of H (adaptive Simpson, 1e-9), the
//      Richardson extrapolation of central differences of H is dH/dB (median 1e-8), and the law is C1 at its cut, its
//      range end, its blend end and its knee ends (the object knee is C0 there, by its definition);
//   5. identities: the object knee is the legacy knee bit for bit; Js_T and Ms_A_m = Js_T/mu0 give the same bits; the
//      Brillouin law with J = 1/2 is the tanh law; a temperature family at a member's temperature is that member bit
//      for bit; a family whose saturation magnetization is linear in T is reproduced between its members; an
//      expression of Brauer's reluctivity is the Brauer law (cut, H, w); an effective curve of a law that is linear
//      below its knee is that line;
//   6. a temperature family of two tables: its data end is where the first member leaves its data; admissible;
//   7. the kernel checks of the magnetic kernels' test (3D form, with and without a background) for every law;
//   8. flags, the tally and several threads.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "../src/magnetic_kernels.hpp"
#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/spec.hpp"
#include "axionmultiphysics/units.hpp"

using axmp::BHLaw;
using axmp::LawContext;
using axmp::LawUsage;
using axmp::LawWant;
using axmp::MagneticLawPoint;
using nlohmann::json;
namespace mk = axmp::magnetic;

namespace {

constexpr double kMu0 = axmp::units::mu0;
const double kNuVac = 1.0 / axmp::units::mu0;
constexpr double kEps = 2.220446049250313e-16;
int g_failures = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    if (g_failures <= 80) std::printf("FAIL: %s\n", what.c_str());
  }
}

std::string num(double x) {
  char b[64];
  std::snprintf(b, sizeof b, "%.17g", x);
  return b;
}

double rel(double a, double b) {
  const double s = std::max(std::fabs(a), std::fabs(b));
  return s == 0.0 ? 0.0 : std::fabs(a - b) / s;
}

json design_with(const json& material) {
  json region = json::object();
  region["name"] = "core";
  region["shape"] = json::parse(R"({"rect": {"r": [0.0, 0.1], "z": [0.0, 0.1]}})");
  region["material"] = "m";
  json d = json::object();
  d["schema"] = "axionmultiphysics.design/1";
  d["name"] = "bh_law_families";
  d["materials"] = json::object();
  d["materials"]["m"] = material;
  d["regions"] = json::array({region});
  return d;
}

struct Built {
  axmp::spec::Design design;
  std::unique_ptr<BHLaw> law;
  json details;
  double mu_r = 0.0;
};

// Parses a design whose material "m" is {"kind": "iron", "bh": bh}, and builds its law.
Built build(const json& bh) {
  json mat = {{"kind", "iron"}, {"bh", bh}};
  Built b{axmp::spec::parse_design(design_with(mat)), nullptr, json(), 0.0};
  b.law = axmp::make_bh(b.design.materials.at("m").bh);
  b.details = b.law->report().details;
  b.mu_r = b.design.materials.at("m").mu_r;
  return b;
}

std::vector<std::string> finding_codes(const axmp::spec::Design& d) {
  std::vector<std::string> out;
  for (const auto& f : d.findings) out.push_back(f.error.code());
  std::sort(out.begin(), out.end());
  return out;
}

json load_reference() {
#ifdef AXMP_SOURCE_DIR
  const std::string path = std::string(AXMP_SOURCE_DIR) + "/cpp/tests/data/bh_law_families_reference.json";
#else
  const std::string path = "cpp/tests/data/bh_law_families_reference.json";
#endif
  std::ifstream f(path);
  if (!f) {
    std::printf("FAIL: cannot read %s\n", path.c_str());
    std::exit(1);
  }
  return json::parse(f);
}

double num_or_nan(const json& c, const char* key) {
  return c.contains(key) && c.at(key).is_number() ? c.at(key).get<double>() : std::numeric_limits<double>::quiet_NaN();
}

// The law's scale: its data end where it has one, else its saturation polarization, else its cut.
double scale_of(const json& c) {
  const double Bm = num_or_nan(c, "B_max_T");
  if (std::isfinite(Bm)) return Bm;
  const double J = num_or_nan(c, "J_saturation_T");
  if (std::isfinite(J)) return J;
  return num_or_nan(c, "B_cut_T");
}

// The joints of a case (where the law is only C1, or C0 for the knee): the cut, the range end, the blend end, the
// knee ends.
std::vector<double> joints_of(const json& c) {
  std::vector<double> j;
  for (const char* k : {"B_cut_T", "B_max_T", "B_blend_end_T"}) {
    const double x = num_or_nan(c, k);
    if (std::isfinite(x)) j.push_back(x);
  }
  if (c.contains("B_joints_T"))
    for (const auto& x : c.at("B_joints_T")) j.push_back(x.get<double>());
  if (c.at("bh").at("law") == "knee") j.push_back(c.at("bh").at("B_sat_T").get<double>());
  return j;
}

// Adaptive Simpson (as the object-table test): exact on cubic pieces, refines around joints, budgeted.
template <class F>
double simpson_rec(F& f, double a, double b, double fa, double fm, double fb, double whole, double tol, int depth,
                   long long& budget) {
  const double m = 0.5 * (a + b), lm = 0.5 * (a + m), rm = 0.5 * (m + b);
  const double flm = f(lm), frm = f(rm);
  budget -= 2;
  const double left = (m - a) / 6 * (fa + 4 * flm + fm), right = (b - m) / 6 * (fm + 4 * frm + fb);
  if (depth >= 40 || budget <= 0 || std::fabs(left + right - whole) <= 15 * std::max(tol, 1e-14 * std::fabs(whole)))
    return left + right + (left + right - whole) / 15;
  return simpson_rec(f, a, m, fa, flm, fm, left, 0.5 * tol, depth + 1, budget) +
         simpson_rec(f, m, b, fm, frm, fb, right, 0.5 * tol, depth + 1, budget);
}
template <class F>
double integrate(F f, double a, double b, double tol) {
  double s = 0.0;
  const int n = 64;
  long long budget = 4000000;
  for (int i = 0; i < n; ++i) {
    const double x0 = a + (b - a) * i / n, x1 = a + (b - a) * (i + 1) / n, xm = 0.5 * (x0 + x1);
    const double f0 = f(x0), fm = f(xm), f1 = f(x1);
    s += simpson_rec(f, x0, x1, f0, fm, f1, (x1 - x0) / 6 * (f0 + 4 * fm + f1), tol / n, 0, budget);
  }
  return s;
}

std::string str_or(const json& j, const char* key) {
  return j.contains(key) && j.at(key).is_string() ? j.at(key).get<std::string>() : std::string("<missing>");
}

// ------------------------------------------------------------------------------------------- 1, 2: the reference
void test_against_reference(const json& c) {
  const std::string name = c.at("name").get<std::string>();
  const std::string cls = c.at("kind_class").get<std::string>();
  const std::string kind = c.at("bh").at("law").get<std::string>();
  Built b = build(c.at("bh"));
  const BHLaw& L = *b.law;
  const axmp::LawReport rep = L.report();
  check(rep.kind == kind, name + ": report kind " + rep.kind);
  check(rep.isotropic && rep.symmetric_tangent, name + ": isotropic, symmetric tangent");
  check(str_or(b.details, "form") == "object", name + ": details.form object");
  // 2. mu_r
  const double mu_r_law = 1.0 / (kMu0 * L.nu0());
  check(b.mu_r == mu_r_law, name + ": Material::mu_r is 1/(mu0 nu0()) bit for bit: " + num(b.mu_r) + " " + num(mu_r_law));
  check(b.details.contains("mu_r_initial") && b.details.at("mu_r_initial").get<double>() == b.mu_r,
        name + ": details.mu_r_initial is Material::mu_r");
  const double mu_tol = cls == "resampled" ? 1e-12 : 1e-13;
  check(rel(b.mu_r, c.at("mu_r_initial").get<double>()) <= mu_tol,
        name + ": initial relative permeability " + num(b.mu_r) + " against " + num(c.at("mu_r_initial").get<double>()));
  // saturation polarization, cut, range, blend end
  const double Jref = num_or_nan(c, "J_saturation_T");
  if (std::isfinite(Jref))
    check(b.details.contains("J_saturation_T") && rel(b.details.at("J_saturation_T").get<double>(), Jref) <= 1e-12,
          name + ": J_saturation_T against " + num(Jref));
  const double cut = num_or_nan(c, "B_cut_T");
  if (std::isfinite(cut)) {
    const bool has = b.details.contains("cut") && b.details.at("cut").is_object();
    check(has && rel(b.details.at("cut").at("B_T").get<double>(), cut) <= 1e-12, name + ": cut at " + num(cut) + " T");
    if (has)
      check(rel(b.details.at("cut").at("J_T").get<double>(), Jref) <= 1e-12, name + ": the cut's J is the saturation J");
  } else {
    check(!b.details.contains("cut") || b.details.at("cut").is_null(), name + ": no cut");
  }
  const double Bmax = num_or_nan(c, "B_max_T");
  if (std::isfinite(Bmax))
    check(rel(L.range().B_max_T, Bmax) <= 1e-13, name + ": range().B_max_T " + num(L.range().B_max_T) + " against " + num(Bmax));
  else
    check(std::isinf(L.range().B_max_T), name + ": no data end (closed form for every B)");
  // findings
  std::vector<std::string> want;
  for (const auto& x : c.at("findings")) want.push_back(x.get<std::string>());
  std::sort(want.begin(), want.end());
  const std::vector<std::string> got = finding_codes(b.design);
  std::string gs;
  for (const auto& s : got) gs += s + " ";
  check(got == want, name + ": parse-time findings " + gs);
  // the points
  int bad = 0;
  for (const auto& p : c.at("points")) {
    const double B = p.at("B").get<double>(), H = p.at("H").get<double>();
    if (cls == "resampled") {
      const double Hl = L.H(B);
      if (!(std::fabs(Hl - H) <= 3e-8 * std::fabs(H) + 1e-300)) {
        if (++bad <= 6) check(false, name + ": H(" + num(B) + ") = " + num(Hl) + " against " + num(H) + " (3e-8)");
      } else {
        check(true, "");
      }
      continue;
    }
    const double g = p.at("dHdB").get<double>(), w = p.at("w").get<double>(), cond = p.at("cond").get<double>();
    double tH, tg, tw;
    if (cls == "h_driven") {
      tH = 32 * kEps * (1 + cond);
      // dH/dB's relative error is |d ln g / d ln H| (sg, from the reference where it gives it) times H's, plus rounding:
      // 1e-11 covers the mu_r <= 1e4 cases (the review measured 1.6e-11 for a tanh law at mu_r 1e6)
      const double sg = p.contains("sg") ? p.at("sg").get<double>() : 0.0;
      tg = std::max(1e-11, 64 * kEps * (1 + cond) * (1 + sg));
      tw = 1e-12 * (1 + H * B / w);  // w = H B - w*(H): an error of w* (rounding, or 1e-12 of a tabulated w*) scales by w*/w <= H B/w
    } else {
      tH = 1e-12;
      tg = 1e-12;
      tw = 1e-12;
    }
    const double Hl = L.H(B), gl = L.dHdB(B), wl = L.energy(B);
    const bool ok = std::fabs(Hl - H) <= tH * std::fabs(H) && std::fabs(gl - g) <= tg * std::fabs(g) &&
                    std::fabs(wl - w) <= tw * std::fabs(w);
    if (!ok && ++bad <= 6)
      check(false, name + " at B = " + num(B) + ": H " + num(Hl) + " / " + num(H) + " (rel " + num(rel(Hl, H)) + ", tol " +
                       num(tH) + "); dH/dB " + num(gl) + " / " + num(g) + " (rel " + num(rel(gl, g)) + "); w " + num(wl) +
                       " / " + num(w) + " (rel " + num(rel(wl, w)) + ", tol " + num(tw) + ")");
    else
      check(ok, name + " at B = " + num(B));
  }
  if (bad > 6) check(false, name + ": " + std::to_string(bad) + " points differ in all");
}

// The report details every law carries (design 4.3), with the values of each kind.
void test_report_details(const json& c) {
  const std::string name = c.at("name").get<std::string>();
  const std::string kind = c.at("bh").at("law").get<std::string>();
  Built b = build(c.at("bh"));
  const json& d = b.details;
  for (const char* k : {"form", "mu_r_initial", "J_saturation_T", "J_saturation_source", "out_of_range", "curve", "T_K",
                        "at_T_K", "source", "parameters", "admissibility", "cut", "energy"})
    check(d.contains(k), name + ": details has '" + std::string(k) + "'");
  if (!d.contains("admissibility") || !d.contains("energy") || !d.contains("J_saturation_source")) return;
  const bool family = kind == "langevin" || kind == "brillouin" || kind == "tanh" || kind == "froehlich_kennelly" ||
                      kind == "arctan";
  const bool cut = c.at("B_cut_T").is_number();
  std::string adm = "by_construction", src = "parameter", energy = "closed_form";
  if (kind == "brauer" || kind == "marrocco") adm = "enforced_by_cut";
  if (kind == "expression") adm = "sampled";
  if (cut) src = "cut";
  if (kind == "smooth_knee" || kind == "knee") src = "closed_form";
  if (kind == "expression" && !cut) src = "continuation";
  if (kind == "effective") src = "continuation";
  if (kind == "temperature") src = "mixture";
  if (kind == "marrocco" || kind == "expression") energy = "tabulated";
  if (kind == "effective") energy = "resampled_cubic";
  if (kind == "temperature") energy = "mixture_legendre";
  check(str_or(d.at("admissibility"), "result") == adm, name + ": admissibility.result " +
                                                             str_or(d.at("admissibility"), "result") + " (" + adm + ")");
  check(str_or(d, "J_saturation_source") == src, name + ": J_saturation_source " + str_or(d, "J_saturation_source") +
                                                      " (" + src + ")");
  check(str_or(d.at("energy"), "kind") == energy, name + ": energy.kind " + str_or(d.at("energy"), "kind") + " (" + energy + ")");
  if (energy == "tabulated")
    check(str_or(d.at("energy"), "rule") == "gauss_legendre_8" && d.at("energy").value("points", 0) > 4000,
          name + ": the tabulated energy states its rule and points");
  if (kind == "expression") {
    const json& a = d.at("admissibility");
    check(a.value("points", 0) == 8000 && a.value("log_points_per_decade", 0) == 500,
          name + ": the sampled check states 8000 points (8001 less the shared end) and 500 per decade: " + a.dump());
    const std::string field = c.at("bh").at("of").at(0).get<std::string>();
    const double xe = c.at("bh").at("range").at(field).at(1).get<double>();
    check(rel(a.value("uniform_spacing", 0.0), xe / 4000) <= 1e-15 && rel(a.value("log_from", 0.0), 1e-8 * xe) <= 1e-15,
          name + ": the sample's spacing and log start: " + a.dump());
  }
  if (family) {
    std::vector<std::string> given;
    for (const char* k : {"Ms_A_m", "Js_T", "a_A_m", "mu_r_initial", "J"})
      if (c.at("bh").contains(k)) given.push_back(k);
    std::vector<std::string> got;
    if (d.at("parameters").contains("given"))
      for (const auto& x : d.at("parameters").at("given")) got.push_back(x.get<std::string>());
    std::sort(given.begin(), given.end());
    std::sort(got.begin(), got.end());
    check(got == given, name + ": parameters.given lists the user's keys");
    check(rel(d.at("parameters").value("Ms_A_m", 0.0), c.at("Ms_A_m").get<double>()) <= 1e-14 &&
              rel(d.at("parameters").value("a_A_m", 0.0), c.at("a_A_m").get<double>()) <= 1e-14,
          name + ": parameters Ms_A_m and a_A_m as used");
    check(d.at("out_of_range").is_null(), name + ": out_of_range null for a family");
  }
}

// ------------------------------------------------------------------------------------------- 3, 4: one admissible law
void test_admissible_and_consistent(const json& c) {
  const std::string name = c.at("name").get<std::string>();
  const std::string cls = c.at("kind_class").get<std::string>();
  Built b = build(c.at("bh"));
  const BHLaw& L = *b.law;
  const double S = scale_of(c);
  const double Bend = 3.0 * S;
  std::vector<double> Bs;
  for (int i = 1; i <= 20000; ++i) Bs.push_back(Bend * i / 20000.0);
  for (int k = 1; k <= 60; ++k) Bs.push_back(S * std::pow(10.0, -k / 6.0));
  std::sort(Bs.begin(), Bs.end());
  double gmax = 0.0, gmin = std::numeric_limits<double>::infinity();
  bool increasing = true, w_increasing = true;
  double Hprev = 0.0, wprev = 0.0;
  for (double B : Bs) {
    const double g = L.dHdB(B), H = L.H(B), w = L.energy(B);
    gmax = std::max(gmax, g);
    gmin = std::min(gmin, g);
    if (!(H > Hprev)) increasing = false;
    if (!(w > wprev)) w_increasing = false;
    Hprev = H;
    wprev = w;
  }
  // and on a grid that is logarithmic in H (2001 points, 1e-6 to 1e4 times H at the scale), at B = B_of_H(H): a law
  // whose knee is narrow in B (Brillouin with J = 0.05 at mu_r 1e6 saturates within 5e-5 T, where its derivative's
  // difference form loses its sign) is sampled there, which the uniform grid in B is not sure to do
  {
    const double HS = L.H(S);
    for (int k = 0; k <= 2000; ++k) {
      const double B = L.B_of_H(HS * std::pow(10.0, -6.0 + 10.0 * k / 2000.0));
      const double g = L.dHdB(B);
      gmax = std::max(gmax, g);
      gmin = std::min(gmin, g);
    }
  }
  const double slack = cls == "resampled" ? 1e-9 : 1e-12;
  check(gmax <= kNuVac * (1.0 + slack), name + ": dH/dB <= 1/mu0: largest dH/dB mu0 = " + num(gmax * kMu0));
  check(gmin > 0.0, name + ": dH/dB > 0: smallest " + num(gmin));
  check(increasing, name + ": H increasing in B");
  check(w_increasing, name + ": w increasing in B");
  const double Hend = L.H(Bend), wend = L.energy(Bend);
  check(L.H(0.0) == 0.0 && L.energy(0.0) == 0.0, name + ": H(0) = 0 and w(0) = 0");
  // A law with mu_r_initial >= 1e5 and an exponential approach to saturation (Brillouin with J = 0.05 at mu_r 1e6:
  // dH/dB rises from 0.3 to 1 times 1/mu0 within 2e-5 T at its J_s, measured on the stub) is integrated on either side
  // of a 0.2 % window around J_s, which no adaptive Simpson started on 64 panels is sure to resolve; the window's
  // tangent is the Richardson test's.
  const double Jref = num_or_nan(c, "J_saturation_T");
  const bool stiff = c.at("mu_r_initial").get<double>() >= 1e5 && std::isfinite(Jref) && 1.001 * Jref < Bend;
  std::vector<std::pair<double, double>> spans;
  if (stiff) spans = {{0.0, 0.999 * Jref}, {1.001 * Jref, Bend}};
  else spans = {{0.0, Bend}};
  for (const auto& sp : spans) {
    const double dH = L.H(sp.second) - L.H(sp.first);
    const double intg = integrate([&](double x) { return L.dHdB(x); }, sp.first, sp.second, 1e-12 * L.H(sp.second));
    check(std::fabs(intg - dH) <= 1e-9 * L.H(sp.second), name + ": H(b) - H(a) is the integral of dH/dB on [" +
                                                             num(sp.first) + ", " + num(sp.second) + "]: " + num(dH) +
                                                             " against " + num(intg));
  }
  const double intH = integrate([&](double x) { return L.H(x); }, 0.0, Bend, 1e-12 * wend);
  check(std::fabs(intH - wend) <= 1e-9 * wend, name + ": w(B) is the integral of H: " + num(wend) + " against " + num(intH));
  // Richardson: the laws inverted to round-off carry a noise of cond eps in H, so the step is 1e-4 B (noise below
  // 113 eps / 1e-4 = 2.5e-10 here; truncation O(1e-16)); the resampled cubics take 1e-6 B as the table test does.
  {
    const std::vector<double> joints = joints_of(c);
    const double step = cls == "resampled" ? 1e-6 : 1e-4;
    std::mt19937_64 rng(4242);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> errs;
    while (errs.size() < 2000) {
      const double B = Bend * u01(rng) + 1e-9 * S;
      const double d = step * B;
      bool near = false;
      for (double J : joints)
        if (std::fabs(B - J) <= 2 * d) near = true;
      if (near) continue;
      const double D1 = (L.H(B + d) - L.H(B - d)) / (2 * d), D2 = (L.H(B + 0.5 * d) - L.H(B - 0.5 * d)) / d;
      errs.push_back(std::fabs((4 * D2 - D1) / 3 / L.dHdB(B) - 1.0));
    }
    std::sort(errs.begin(), errs.end());
    check(errs[errs.size() / 2] <= 1e-8, name + ": dH/dB is the derivative of H: median relative difference " +
                                             num(errs[errs.size() / 2]) + " (1e-8)");
    check(errs[errs.size() * 99 / 100] <= 1e-6, name + ": dH/dB is the derivative of H: 99th percentile " +
                                                    num(errs[errs.size() * 99 / 100]) + " (1e-6)");
  }
  // C1 at the joints (the object knee: C0 at B_sat, where the slope jumps from 1/(mu0 mu_r) to 1/mu0)
  // H: its jump across 2e-11 J beyond what the slopes on the two sides allow (a jump of H would remain; the knee's slope
  // change is allowed for); dH/dB: across 2e-13 J (an H-driven cut has a large d2H/dB2 on its admissible side: at
  // 2e-11 the slope of M = Ms sin(H/h0) still differs by 1e-5 from the cut's)
  for (double J : joints_of(c)) {
    const double lo = J * (1.0 - 1e-11), hi = J * (1.0 + 1e-11);
    const double allow = std::fabs(L.dHdB(hi) - L.dHdB(lo)) * (hi - lo);
    check(std::fabs(L.H(hi) - (L.H(lo) + L.dHdB(lo) * (hi - lo))) <= 1e-12 * L.H(hi) + allow,
          name + ": H continuous at " + num(J) + ": " + num(L.H(lo)) + " | " + num(L.H(hi)));
    const bool knee = c.at("bh").at("law") == "knee";
    const double lo2 = J * (1.0 - 1e-13), hi2 = J * (1.0 + 1e-13);
    if (knee && J == c.at("bh").at("B_sat_T").get<double>())
      check(rel(L.dHdB(hi2), kNuVac) <= 1e-15 && rel(L.dHdB(lo2), kNuVac / c.at("bh").at("mu_r").get<double>()) <= 1e-15,
            name + ": the knee's slope jumps at B_sat");
    else
      check(rel(L.dHdB(lo2), L.dHdB(hi2)) <= 1e-6, name + ": dH/dB continuous at " + num(J) + ": " + num(L.dHdB(lo2)) +
                                                       " | " + num(L.dHdB(hi2)));
  }
  for (double B : {1e3, 1e6, 1e9}) {
    const double H = L.H(B), g = L.dHdB(B), w = L.energy(B);
    check(std::isfinite(H) && std::isfinite(g) && std::isfinite(w), name + ": finite at B = " + num(B));
    check(rel(g, kNuVac) <= 1e-6, name + ": slope 1/mu0 far beyond, at B = " + num(B) + ": " + num(g * kMu0));
  }
}

// ------------------------------------------------------------------------------------------- 5: identities
json member(const json& ref, const std::string& name) {
  for (const auto& c : ref.at("cases"))
    if (c.at("name") == name) return c;
  throw std::runtime_error("no case " + name);
}

std::vector<double> probe_points(double S) {
  std::vector<double> Bs;
  for (int i = 0; i < 400; ++i) Bs.push_back(S * std::pow(10.0, -6.0 + 6.5 * i / 399.0));
  for (int i = 1; i <= 600; ++i) Bs.push_back(3.0 * S * i / 600.0);
  return Bs;
}

bool same_bits(const BHLaw& a, const BHLaw& b, double S, std::string& where) {
  for (double B : probe_points(S))
    if (a.H(B) != b.H(B) || a.dHdB(B) != b.dHdB(B) || a.energy(B) != b.energy(B)) {
      where = num(B);
      return false;
    }
  return true;
}

void test_identities(const json& ref) {
  std::string at;
  // the object knee is the legacy knee
  {
    Built o = build(json{{"law", "knee"}, {"mu_r", 1000.0}, {"B_sat_T", 1.6}, {"allow_c0", true}});
    axmp::spec::BHCurve legacy;
    legacy.model = "knee";
    legacy.mu_r = 1000.0;
    legacy.B_sat = 1.6;
    const auto l = axmp::make_bh(legacy);
    check(same_bits(*o.law, *l, 1.6, at), "the object knee is the legacy knee bit for bit (differs at B = " + at + ")");
  }
  // Js_T and Ms_A_m = Js_T/mu0
  {
    Built a = build(json{{"law", "langevin"}, {"Js_T", 1.6}, {"a_A_m", 120.0}});
    Built b = build(json{{"law", "langevin"}, {"Ms_A_m", 1.6 / kMu0}, {"a_A_m", 120.0}});
    check(same_bits(*a.law, *b.law, 1.6, at), "Js_T and Ms_A_m = Js_T/mu0 give the same law (differs at " + at + ")");
  }
  // Brillouin J = 1/2 is tanh
  {
    Built br = build(json{{"law", "brillouin"}, {"Ms_A_m", 1.2e6}, {"a_A_m", 400.0}, {"J", 0.5}});
    Built th = build(json{{"law", "tanh"}, {"Ms_A_m", 1.2e6}, {"a_A_m", 400.0}});
    double worst = 0.0;
    for (double B : probe_points(1.5)) {
      const double H = th.law->H(B), cond = B / H * th.law->dHdB(B);
      worst = std::max(worst, rel(br.law->H(B), H) / (64 * kEps * (1 + cond)));
    }
    check(worst <= 1.0, "Brillouin J = 1/2 is the tanh law: largest error over 64 eps (1 + cond) = " + num(worst));
    check(rel(br.mu_r, th.mu_r) <= 1e-14, "Brillouin J = 1/2: the initial permeability of tanh");
  }
  // a temperature family at a member's temperature is that member
  {
    const json& c = member(ref, "temperature_mixed_kinds");
    json fam = c.at("bh");
    for (int k = 0; k < 3; ++k) {
      const json& m = fam.at("curves").at(k);
      fam["at_T_K"] = m.at("T_K");
      Built f = build(fam);
      Built s = build(m);
      check(same_bits(*f.law, *s.law, 2.0, at), "temperature at the member's T_K " + m.at("T_K").dump() +
                                                    " is the member bit for bit (differs at " + at + ")");
      check(f.mu_r == s.mu_r && f.law->range().B_max_T == s.law->range().B_max_T,
            "temperature at a member: its mu_r and range");
      check(str_or(f.details, "interpolation") == "member" && f.details.value("member", -1) == k,
            "temperature at a member: interpolation \"member\", member " + std::to_string(k));
    }
  }
  // Ms linear in T: the mixture is the Langevin law of the interpolated Ms
  {
    const json& c = member(ref, "temperature_linear_Ms");
    Built f = build(c.at("bh"));
    Built l = build(json{{"law", "langevin"}, {"Ms_A_m", c.at("Ms_mid_A_m").get<double>()}, {"a_A_m", 100.0}});
    double worst = 0.0;
    for (double B : probe_points(c.at("J_saturation_T").get<double>())) {
      const double H = l.law->H(B), cond = B / H * l.law->dHdB(B);
      worst = std::max(worst, rel(f.law->H(B), H) / (64 * kEps * (1 + cond)));
    }
    check(worst <= 1.0, "a family with Ms linear in T is the Langevin law of the interpolated Ms: worst/tol " + num(worst));
    check(rel(f.details.value("theta", 0.0), c.at("theta").get<double>()) <= 1e-15 &&
              str_or(f.details, "interpolation") == "linear_in_T",
          "temperature: theta and the interpolation rule in the report");
  }
  // an expression of Brauer's reluctivity is the Brauer law
  {
    Built e = build(member(ref, "expr_nu_brauer").at("bh"));
    Built f = build(member(ref, "brauer").at("bh"));
    const double ce = e.details.at("cut").at("B_T").get<double>(), cf = f.details.at("cut").at("B_T").get<double>();
    check(rel(ce, cf) <= 1e-12, "the expression's cut (sampled, then bisected) is Brauer's: " + num(ce) + " " + num(cf));
    double wH = 0, ww = 0;
    for (double B : probe_points(1.9)) {
      wH = std::max(wH, rel(e.law->H(B), f.law->H(B)));
      ww = std::max(ww, rel(e.law->energy(B), f.law->energy(B)));
    }
    check(wH <= 1e-12 && ww <= 1e-12, "the expression is the Brauer law: H " + num(wH) + ", w " + num(ww) + " (1e-12)");
  }
  // effective curves of a law linear below its knee: the line, by every method
  for (const char* method : {"simple_energy", "average_energy", "first_harmonic"})
    for (const char* sinus : {"H", "B"}) {
      const json base = {{"law", "smooth_knee"}, {"mu_r", 2000.0}, {"B_sat_T", 1.5}, {"knee_width_T", 0.1}};
      Built e = build(json{{"law", "effective"}, {"method", method}, {"sinusoidal", sinus}, {"of_law", base},
                           {"range", {{"B_mag", {0, 2.0}}}}});
      Built s = build(base);
      check(e.mu_r == s.mu_r, std::string("effective ") + method + " " + sinus + ": mu_r is the base's bit for bit");
      double worst = 0;
      for (int i = 1; i <= 200; ++i) {
        const double B = 1.3 * i / 200.0;  // below B_sat - width = 1.4 T (and below it in B_eff for every method)
        worst = std::max(worst, rel(e.law->H(B), B / (kMu0 * 2000.0)));
      }
      check(worst <= 3e-8, std::string("effective ") + method + " " + sinus + " of a law linear below 1.3 T is the line: " +
                               num(worst));
      check(e.details.contains("resampling") && e.details.at("resampling").value("max_deviation", 1.0) <= 1e-8 &&
                e.details.at("resampling").value("bound", 0.0) == 1e-8,
            std::string("effective ") + method + " " + sinus + ": resampling within its bound 1e-8: " +
                (e.details.contains("resampling") ? e.details.at("resampling").dump() : std::string("no resampling")));
    }
}

// ------------------------------------------------------------------------------------------- 6: a family of tables
json fk_table(double Js, double mur) {
  const double Ms = Js / kMu0, a = Ms / (mur - 1.0);
  json H = json::array(), B = json::array();
  for (double h : {0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1e3, 1e4, 1e5}) {
    H.push_back(h);
    B.push_back(kMu0 * (h + Ms * h / (a + h)));
  }
  return {{"law", "table"}, {"H_A_m", H}, {"B_T", B}};
}

void test_family_of_tables() {
  json t1 = fk_table(2.1, 2e4), t2 = fk_table(2.0, 1e4);
  t1["T_K"] = 4.2;
  t2["T_K"] = 77.0;
  t2["out_of_range"] = "error";
  Built f = build(json{{"law", "temperature"}, {"at_T_K", 40.0}, {"curves", {t1, t2}}});
  Built m1 = build(t1), m2 = build(t2);
  const double th = (40.0 - 4.2) / (77.0 - 4.2);
  // the data end: where the first member leaves its data (H_min = the smaller of the members' H at their data ends)
  const double H1 = m1.law->H(m1.law->range().B_max_T), H2 = m2.law->H(m2.law->range().B_max_T);
  const double Hmin = std::min(H1, H2);
  const double Bmix = (1 - th) * m1.law->B_of_H(Hmin) + th * m2.law->B_of_H(Hmin);
  check(rel(f.law->range().B_max_T, Bmix) <= 1e-11, "family of tables: data end " + num(f.law->range().B_max_T) +
                                                        " against " + num(Bmix));
  check(str_or(f.details, "out_of_range") == "error", "family of tables: out_of_range \"error\" when a member says so");
  // the mixture at given H: B is the theta-mix of the members' B
  for (double H : {1.0, 30.0, 700.0, 5e4}) {
    const double B = (1 - th) * m1.law->B_of_H(H) + th * m2.law->B_of_H(H);
    check(rel(f.law->H(B), H) <= 1e-11, "family of tables: H at the mixed B, H = " + num(H) + ": " + num(f.law->H(B)));
  }
  check(rel(f.mu_r, (1 - th) * m1.mu_r + th * m2.mu_r) <= 1e-13, "family of tables: mu_r is the theta-mix of the members'");
  // admissible in between and beyond
  const double S = 2.5;
  double gmax = 0, gmin = 1e300;
  for (int i = 1; i <= 20000; ++i) {
    const double g = f.law->dHdB(3 * S * i / 20000.0);
    gmax = std::max(gmax, g);
    gmin = std::min(gmin, g);
  }
  check(gmax <= kNuVac * (1 + 1e-12) && gmin > 0, "family of tables: 0 < dH/dB <= 1/mu0");
  MagneticLawPoint p;
  LawContext ctx;
  const double Bm = f.law->range().B_max_T;
  const double Bz[3] = {0, 0, Bm}, Bz2[3] = {0, 0, Bm * (1 + 1e-9)};
  f.law->eval(Bz, Bm, ctx, LawWant::all, p);
  check(!p.extrapolated, "family of tables: not extrapolated at its data end");
  f.law->eval(Bz2, Bm * (1 + 1e-9), ctx, LawWant::all, p);
  check(p.extrapolated, "family of tables: extrapolated beyond its data end");
}

// ------------------------------------------------------------------------------------------- 7: kernels
void kernel_checks(const std::string& name, const BHLaw* law, double BN, double Bblend) {
  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  auto unit = [&](double v[3]) {
    double s;
    do {
      for (int i = 0; i < 3; ++i) v[i] = u(rng);
      s = mk::norm3(v);
    } while (s < 1e-3);
    for (int i = 0; i < 3; ++i) v[i] /= s;
  };
  std::vector<double> mags = {1e-7 * BN, 1e-3 * BN, 0.05 * BN, 0.3 * BN, 0.7 * BN, 0.95 * BN, 1.05 * BN,
                              0.5 * (BN + Bblend), Bblend * 1.01, 2.0 * Bblend, 10.0 * Bblend};
  int nchecked = 0;
  for (double bt : mags)
    for (int rep = 0; rep < 4; ++rep)
      for (int withbg = 0; withbg < 2; ++withbg) {
        double dir[3], bg[3] = {0, 0, 0}, c[3];
        unit(dir);
        if (withbg) {
          double e[3];
          unit(e);
          for (int i = 0; i < 3; ++i) bg[i] = 0.4 * bt * e[i];
        }
        for (int i = 0; i < 3; ++i) c[i] = bt * dir[i] - bg[i];
        const double* Bbg = withbg ? bg : nullptr;
        const double bb = withbg ? mk::norm3(bg) : 0.0;
        const double cn = mk::norm3(c);
        double F[3], K[3][3];
        mk::flux_3d(law, 0.0, c, cn, Bbg, F);
        mk::tangent_3d(law, 0.0, c, cn, Bbg, false, K);
        const double nu_t = law->nu(bt);
        const double Hscale = nu_t * bt + kNuVac * bb + law->nu0() * 1e-3;
        const double wscale = law->energy(bt) + kNuVac * bb * cn + 1e-300;
        double Kmax = 0;
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) Kmax = std::max(Kmax, std::fabs(K[i][j]));
        const double h = bt < 1e-2 ? std::max(1e-6 * bt, 1e-12) : 1e-6 * std::max(bt, 1.0);
        auto merit = [&](const double cc[3]) {
          return mk::energy_density_3d(law, 0.0, cc, mk::norm3(cc), mk::dot3(cc, cc), Bbg);
        };
        const std::string at = name + " |B| " + num(bt) + (withbg ? " with a background" : "");
        for (int k = 0; k < 3; ++k) {
          double cp[3] = {c[0], c[1], c[2]}, cm[3] = {c[0], c[1], c[2]};
          cp[k] += h;
          cm[k] -= h;
          const double fd = (merit(cp) - merit(cm)) / (2 * h);
          check(std::fabs(fd - F[k]) <= 1e-6 * Hscale + 8e-16 * wscale / h,
                "residual is the gradient of the merit: " + at + " component " + std::to_string(k) + ": fd " + num(fd) +
                    " F " + num(F[k]));
          double Fp[3], Fm[3];
          mk::flux_3d(law, 0.0, cp, mk::norm3(cp), Bbg, Fp);
          mk::flux_3d(law, 0.0, cm, mk::norm3(cm), Bbg, Fm);
          for (int i = 0; i < 3; ++i) {
            const double fdk = (Fp[i] - Fm[i]) / (2 * h);
            check(std::fabs(fdk - K[i][k]) <= (bt < 1e-2 ? 1e-4 : 2e-6) * Kmax + 8e-16 * Hscale / h,
                  "tangent is the Jacobian of the residual: " + at + " (" + std::to_string(i) + "," + std::to_string(k) +
                      "): fd " + num(fdk) + " K " + num(K[i][k]));
          }
        }
        double q = 0;
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) {
            check(std::fabs(K[i][j] - K[j][i]) <= 1e-14 * Kmax, "tangent symmetric: " + at);
            q += dir[i] * K[i][j] * dir[j];
          }
        check(q > 0, "tangent positive definite: " + at);
        ++nchecked;
      }
  check(nchecked == static_cast<int>(mags.size()) * 8, name + ": every kernel state checked");
}

void test_kernels(const json& ref) {
  for (const json& c : ref.at("cases")) {
    if (c.at("bh").at("law") == "knee") continue;  // C0 at B_sat; the legacy knee's kernels are the kernel test's
    Built b = build(c.at("bh"));
    const double S = scale_of(c);
    // the scale lies away from every joint by more than 5 %: cut, range end and blend end are at or beyond it,
    // smooth-knee ends at B_sat -+ width with B_sat above J_sat
    kernel_checks(c.at("name").get<std::string>(), b.law.get(), 0.8 * S, 1.6 * S);
  }
}

// ------------------------------------------------------------------------------------------- 8: flags, threads
void test_flags_and_threads(const json& ref) {
  // an expression law: extrapolated beyond its range end only
  {
    Built b = build(member(ref, "expr_H_poly").at("bh"));
    const BHLaw& L = *b.law;
    const double BN = L.range().B_max_T;
    check(BN == 1.8, "expression: data end at the range end 1.8 T: " + num(BN));
    LawUsage u;
    LawContext ctx;
    ctx.usage = &u;
    MagneticLawPoint p;
    auto at = [&](double Bz) {
      const double B[3] = {0.0, 0.0, Bz};
      L.eval(B, std::fabs(Bz), ctx, LawWant::all, p);
      return p.extrapolated;
    };
    check(!at(BN * (1 - 1e-12)) && !at(BN), "expression: not extrapolated at or below its range end");
    check(at(BN * (1 + 1e-12)) && at(1e3), "expression: extrapolated beyond its range end");
    check(u.evaluations == 4 && u.extrapolated == 2 && u.max_B_extrapolated == 1e3, "expression: the tally");
  }
  // families and cut laws: never extrapolated (closed form for every B; the cut is part of the law)
  for (const char* name : {"langevin_ms_a", "brauer", "marrocco", "smooth_knee"}) {
    Built b = build(member(ref, name).at("bh"));
    MagneticLawPoint p;
    LawContext ctx;
    const double B[3] = {0.0, 0.0, 1e3};
    b.law->eval(B, 1e3, ctx, LawWant::all, p);
    check(!p.extrapolated && std::isinf(b.law->range().B_max_T), std::string(name) + ": never extrapolated");
  }
  // several threads, one law: the serial bits
  for (const char* name : {"langevin_js_mur", "marrocco", "expr_M_fk", "expr_nu_brauer", "temperature_mixed_kinds",
                           "effective_first_harmonic_B"}) {
    Built b = build(member(ref, name).at("bh"));
    const BHLaw& L = *b.law;
    std::vector<double> Bs;
    for (int i = 0; i < 2000; ++i) Bs.push_back(5.0 * (i + 0.5) / 2000.0);
    std::vector<double> serial(Bs.size());
    for (size_t i = 0; i < Bs.size(); ++i) serial[i] = L.H(Bs[i]) + L.dHdB(Bs[i]) * 1e-3 + L.energy(Bs[i]) * 1e-6;
    std::atomic<int> bad{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 4; ++t)
      th.emplace_back([&] {
        for (int r = 0; r < 3; ++r)
          for (size_t i = 0; i < Bs.size(); ++i)
            if (L.H(Bs[i]) + L.dHdB(Bs[i]) * 1e-3 + L.energy(Bs[i]) * 1e-6 != serial[i]) ++bad;
      });
    for (auto& t : th) t.join();
    check(bad.load() == 0, std::string(name) + ": concurrent evaluation gives the serial bits");
    check(L.thread_safe() && L.symmetric_tangent() && L.isotropic() == &L, std::string(name) + ": flags");
    // NaN in: no throw, and nothing is flagged
    MagneticLawPoint p;
    LawContext ctx;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double B[3] = {0, 0, nan};
    L.eval(B, nan, ctx, LawWant::all, p);
    check(!p.extrapolated, std::string(name) + ": a NaN |B| is not flagged");
  }
}

}  // namespace

int main() {
  json ref;
  try {
    ref = load_reference();
  } catch (const std::exception& e) {
    std::printf("FAIL: reference: %s\n", e.what());
    return 1;
  }
  auto guarded = [](const std::string& what, auto&& f) {
    try {
      f();
    } catch (const std::exception& e) {
      check(false, what + ": exception " + e.what());
    }
  };
  for (const json& c : ref.at("cases")) {
    const std::string n = c.at("name").get<std::string>();
    guarded("reference " + n, [&] { test_against_reference(c); });
    guarded("details " + n, [&] { test_report_details(c); });
    guarded("admissible " + n, [&] { test_admissible_and_consistent(c); });
  }
  guarded("identities", [&] { test_identities(ref); });
  guarded("family of tables", [] { test_family_of_tables(); });
  guarded("kernels", [&] { test_kernels(ref); });
  guarded("flags", [&] { test_flags_and_threads(ref); });
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
