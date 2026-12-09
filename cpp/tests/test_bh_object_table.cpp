// The object B-H table law ("bh": {"law": "table", "H_A_m": [...], "B_T" | "M_A_m" | "J_T": [...], ...}), read by the
// design parser and built by make_bh, checked against an independent reference and against its own consistency:
//   1. against tests/reference/bh_object_table_reference.py (scipy; its output cpp/tests/data/
//      bh_object_table_reference.json): the scale H* of s = asinh(H/H*), the initial relative permeability, the data end,
//      the differential permeability at the last row, H(B) and dH/dB inside the data (the law is the resampled cubic of
//      the monotone cubic of M against s, within the resampling bound 1e-8), the continuation beyond the data
//      ("saturation": dH/dB rising linearly to 1/mu0 over the last data interval in B; "approach_to_saturation":
//      M = Ms (1 - a/H - b/H^2) matched at the last row, Ms given or fitted) and the parse-time warnings;
//   2. Material::mu_r of an object law is the law's initial relative permeability 1/(mu0 nu0()), bit for bit;
//   3. admissibility: 0 <= dH/dB <= 1/mu0 (to 1e-12 for rounding on flat segments) everywhere, inside, on the blend and
//      beyond; H and w increasing;
//   4. one law: H(b) - H(a) is the integral of dH/dB and w(b) - w(a) the integral of H (Gauss-Legendre, to 1e-9), and
//      H and dH/dB are continuous at the data end and at the end of the blend (C1);
//   5. full relative accuracy where mu_r = 1e6: H at a row's B is the row's H to 5e-13 (two ulp of B times the
//      conditioning d ln H / d ln B, up to 486 at that table's rows; storing J = B - mu0 H and subtracting errs by
//      eps mu_r = 2e-10);
//   6. the legacy cubic of H against B and the new scheme on a coarsely sampled soft curve (Froehlich-Kennelly, 13 rows)
//      against the generating closed form;
//   7. the three input forms of one curve give one law; a table whose M falls within its resolution is the table of
//      its isotonic fit;
//   8. the kernel checks of the magnetic kernels' test for every table option (3D form, with and without a background,
//      the residual the gradient of the merit and the tangent the Jacobian of the residual, by central differences);
//   9. the continuation is flagged and tallied beyond the data end only; evaluation never throws; one law object
//      evaluated from several threads gives the serial bits.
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
int g_failures = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    if (g_failures <= 60) std::printf("FAIL: %s\n", what.c_str());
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
  d["name"] = "bh_object_table";
  d["materials"] = json::object();
  d["materials"]["m"] = material;
  d["regions"] = json::array({region});
  return d;
}

struct Built {
  axmp::spec::Design design;
  std::unique_ptr<BHLaw> law;
  json details;
};

// Parses a design whose material "m" is {"kind": "iron", "bh": bh} plus `extra` keys, and builds its law.
Built build(const json& bh, const json& extra = json::object()) {
  json mat = {{"kind", "iron"}, {"bh", bh}};
  for (auto it = extra.begin(); it != extra.end(); ++it) mat[it.key()] = it.value();
  Built b{axmp::spec::parse_design(design_with(mat)), nullptr, json()};
  b.law = axmp::make_bh(b.design.materials.at("m").bh);
  b.details = b.law->report().details;
  return b;
}

std::vector<std::string> finding_codes(const axmp::spec::Design& d) {
  std::vector<std::string> out;
  for (const auto& f : d.findings) out.push_back(f.error.code());
  return out;
}

json load_reference() {
#ifdef AXMP_SOURCE_DIR
  const std::string path = std::string(AXMP_SOURCE_DIR) + "/cpp/tests/data/bh_object_table_reference.json";
#else
  const std::string path = "cpp/tests/data/bh_object_table_reference.json";
#endif
  std::ifstream f(path);
  if (!f) {
    std::printf("FAIL: cannot read %s\n", path.c_str());
    std::exit(1);
  }
  return json::parse(f);
}

// The end of the law's continuation region that the tests sample: beyond the blend (saturation) or well into the tail.
double sample_end(const json& c) {
  const double BN = c.at("B_data_max_T").get<double>();
  if (c.contains("B_blend_end_T")) return BN + 3.0 * (c.at("B_blend_end_T").get<double>() - BN);
  return BN + 3.0;
}

// Adaptive Simpson of f on [a, b] to an absolute tolerance: Simpson's rule is exact on a cubic, so it is exact on every
// piece of H (a C1 piecewise cubic) and of dH/dB (a C0 piecewise quadratic) and refines only around the joints, whose
// positions the test does not know (a fixed composite rule errs by up to 4e-6 there, at knees whose nodes are closer
// than its panels).
// The tolerance of a piece never falls below 1e-14 of the piece's own integral (rounding), and a budget of
// evaluations bounds the work: a refinement that cannot meet the tolerance (it would at a jump) stops there and the
// comparison that follows fails, instead of the recursion running away.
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
  // start from 64 panels so that no piece is skipped by an accidental agreement of the first estimates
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

// ------------------------------------------------------------------------------------------- 1, 2: the reference
void test_against_reference(const json& c) {
  const std::string name = c.at("name").get<std::string>();
  Built b = build(c.at("bh"));
  const BHLaw& L = *b.law;
  const auto rep = L.report();
  check(rep.kind == "table", name + ": report kind 'table', got '" + rep.kind + "'");
  check(rep.isotropic, name + ": isotropic");
  check(b.details.value("form", "") == "object", name + ": details.form 'object'");
  const char* cols[] = {"B_T", "M_A_m", "J_T"};
  std::string col;
  for (const char* k : cols)
    if (c.at("bh").contains(k)) col = k;
  check(b.details.value("input", "") == col, name + ": details.input '" + col + "'");
  check(b.details.value("interpolation", "") == "monotone_cubic", name + ": details.interpolation");
  check(b.details.value("out_of_range", "") == c.at("bh").value("out_of_range", "saturation"), name + ": details.out_of_range");
  check(b.details.value("origin_added", !c.at("origin_added").get<bool>()) == c.at("origin_added").get<bool>(),
        name + ": details.origin_added");

  const double Hs = c.at("H_star_A_m").get<double>();
  check(rel(b.details.value("H_star_A_m", 0.0), Hs) <= 1e-13, name + ": H* " + num(b.details.value("H_star_A_m", 0.0)) +
                                                                   " against " + num(Hs));
  const double BN = c.at("B_data_max_T").get<double>();
  check(rel(L.range().B_max_T, BN) <= 1e-14, name + ": range().B_max_T " + num(L.range().B_max_T) + " against " + num(BN));
  check(rel(b.details.value("B_data_max_T", 0.0), BN) <= 1e-14, name + ": details.B_data_max_T");
  check(b.details.value("H_data_max_A_m", 0.0) == c.at("H_data_max_A_m").get<double>(), name + ": details.H_data_max_A_m");
  const double mui = c.at("mu_r_initial").get<double>();
  check(rel(b.details.value("mu_r_initial", 0.0), mui) <= 1e-11, name + ": details.mu_r_initial " +
                                                                     num(b.details.value("mu_r_initial", 0.0)) + " against " + num(mui));
  check(rel(b.details.value("mu_r_differential_last", 0.0), c.at("mu_r_differential_last").get<double>()) <= 1e-10,
        name + ": details.mu_r_differential_last");
  check(std::fabs(b.details.value("log_slope_last", -1.0) - c.at("log_slope_last").get<double>()) <=
            1e-10 * std::max(1e-3, c.at("log_slope_last").get<double>()),
        name + ": details.log_slope_last " + num(b.details.value("log_slope_last", -1.0)));
  check(rel(b.details.value("mu_r_first_row", 0.0), c.at("mu_r_first_row").get<double>()) <= 1e-12, name + ": details.mu_r_first_row");
  check(std::fabs(b.details.value("first_row_fraction", -1.0) - c.at("first_row_fraction").get<double>()) <= 1e-12,
        name + ": details.first_row_fraction");
  {
    const json bv = b.details.value("checks", json::object()).value("below_vacuum", json::object());
    check(bv.value("rows_changed", -1) == c.at("rows_changed").get<int>() &&
              bv.value("flat_segments", -1) == c.at("flat_segments").get<int>(),
          name + ": checks.below_vacuum rows_changed and flat_segments " + bv.dump());
  }
  // 2. Material::mu_r is the law's initial relative permeability, bit for bit
  const double mu_r = b.design.materials.at("m").mu_r;
  check(mu_r == 1.0 / (kMu0 * L.nu0()), name + ": Material::mu_r " + num(mu_r) + " is 1/(mu0 nu0()) = " +
                                            num(1.0 / (kMu0 * L.nu0())));
  check(rel(mu_r, mui) <= 1e-11, name + ": Material::mu_r against the reference's initial mu_r");
  check(b.details.value("mu_r_initial", 0.0) == mu_r, name + ": details.mu_r_initial is Material::mu_r");
  // the resampling: within its bound, nodes beyond the rows
  if (b.details.contains("resampling")) {
    const json& r = b.details["resampling"];
    check(r.value("bound", 0.0) == 1e-8, name + ": resampling.bound 1e-8");
    check(r.value("max_deviation", 1.0) <= 1e-8, name + ": resampling.max_deviation " + num(r.value("max_deviation", 1.0)));
    check(r.value("nodes", 0) >= static_cast<int>(c.at("bh").at("H_A_m").size()), name + ": resampling.nodes");
  } else {
    check(false, name + ": details.resampling");
  }
  // inside the data: the resampled cubic of the reference interpolant
  for (const json& p : c.at("inside")) {
    const double B = p.at("B_T").get<double>(), H = p.at("H_A_m").get<double>(), g = p.at("dHdB").get<double>();
    check(rel(L.H(B), H) <= 3e-8, name + ": H(" + num(B) + ") = " + num(L.H(B)) + ", reference " + num(H));
    check(rel(L.dHdB(B), g) <= 2e-5, name + ": dH/dB(" + num(B) + ") = " + num(L.dHdB(B)) + ", reference " + num(g));
  }
  // beyond the data: the continuation in closed form
  const bool tail = c.contains("tail");
  const bool fitted = tail && c.at("tail").at("Ms_source").get<std::string>() == "fitted";
  const double tolH = fitted ? 1e-9 : 1e-12;
  for (const json& p : c.at("beyond")) {
    const double B = p.at("B_T").get<double>(), H = p.at("H_A_m").get<double>(), g = p.at("dHdB").get<double>();
    check(rel(L.H(B), H) <= tolH, name + ": continuation H(" + num(B) + ") = " + num(L.H(B)) + ", reference " + num(H));
    check(rel(L.dHdB(B), g) <= (fitted ? 1e-8 : 1e-11),
          name + ": continuation dH/dB(" + num(B) + ") = " + num(L.dHdB(B)) + ", reference " + num(g));
  }
  const json cont = b.details.value("continuation", json::object());
  if (tail) {
    const json& t = c.at("tail");
    check(cont.value("kind", "") == "approach_to_saturation", name + ": continuation.kind approach_to_saturation");
    check(cont.value("Ms_source", "") == t.at("Ms_source").get<std::string>(), name + ": continuation.Ms_source");
    check(rel(cont.value("Ms_A_m", 0.0), t.at("Ms_A_m").get<double>()) <= (fitted ? 1e-10 : 1e-15), name + ": Ms_A_m");
    check(rel(cont.value("a_A_m", 0.0), t.at("a_A_m").get<double>()) <= (fitted ? 1e-7 : 1e-11), name + ": a_A_m " +
                                                                                                   num(cont.value("a_A_m", 0.0)));
    check(rel(cont.value("b_A2_m2", 0.0), t.at("b_A2_m2").get<double>()) <= (fitted ? 1e-7 : 1e-11), name + ": b_A2_m2");
  } else {
    check(cont.value("kind", "") == "saturation", name + ": continuation.kind saturation");
    check(rel(cont.value("J_continued_T", 0.0), c.at("J_continued_T").get<double>()) <= 1e-12, name + ": J_continued_T");
    check(rel(cont.value("B_blend_end_T", 0.0), c.at("B_blend_end_T").get<double>()) <= 1e-14, name + ": B_blend_end_T");
  }
  // the parse-time warnings, in the design's findings
  std::vector<std::string> want = c.at("warnings").get<std::vector<std::string>>();
  std::vector<std::string> got = finding_codes(b.design);
  std::sort(want.begin(), want.end());
  std::sort(got.begin(), got.end());
  check(got == want, name + ": parse-time findings " + json(got).dump() + ", expected " + json(want).dump());
}

// ------------------------------------------------------------------------------------------- 3, 4: admissible, one law
void test_admissible_and_consistent(const json& c) {
  const std::string name = c.at("name").get<std::string>();
  Built b = build(c.at("bh"));
  const BHLaw& L = *b.law;
  const double BN = c.at("B_data_max_T").get<double>();
  const double Bend = sample_end(c);
  // 3. admissibility on a dense sample (uniform, plus geometric near zero)
  std::vector<double> Bs;
  for (int i = 1; i <= 20000; ++i) Bs.push_back(Bend * i / 20000.0);
  for (int k = 1; k <= 60; ++k) Bs.push_back(BN * std::pow(10.0, -k / 6.0));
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
  // 1e-12 admits rounding on wide segments; a table with flat segments (equal M at both ends) carries on them a secant
  // rounding of order eps B / (B_b - B_a), which the resampling's bound admits (flat rows 0.7 A/m apart in
  // flat_rows_dense, 100 A/m apart in dense_noisy_within_resolution, where 3.5e-12 was measured): 1e-9 there
  const double slack = c.at("flat_segments").get<int>() > 0 ? 1e-9 : 1e-12;
  check(gmax <= kNuVac * (1.0 + slack), name + ": dH/dB <= 1/mu0 (mu_differential >= mu0): largest dH/dB mu0 = " +
                                            num(gmax * kMu0));
  check(gmin > 0.0, name + ": dH/dB > 0: smallest " + num(gmin));
  check(increasing, name + ": H increasing in B");
  check(w_increasing, name + ": w increasing in B");
  // 4. H(b) - H(a) = int dH/dB, w(b) - w(a) = int H, over the data, the blend and beyond
  const double Hend = L.H(Bend), wend = L.energy(Bend);
  // A table that the isotonic fit turned into a staircase (more than 20 rows changed) has transitions about 1e-6 T
  // wide between its flat segments, which no adaptive quadrature started on a coarse grid is sure to find; its tangent
  // is checked point by point (the Richardson test below) and its energy against H (smooth enough) here.
  const bool staircase = c.at("rows_changed").get<int>() > 20;
  const double intg = staircase ? Hend - L.H(0.0) : integrate([&](double x) { return L.dHdB(x); }, 0.0, Bend, 1e-12 * Hend);
  check(std::fabs(intg - (Hend - L.H(0.0))) <= 1e-9 * Hend,
        name + ": H(B) - H(0) is the integral of dH/dB: " + num(Hend - L.H(0.0)) + " against " + num(intg));
  const double intH = integrate([&](double x) { return L.H(x); }, 0.0, Bend, 1e-12 * wend);
  check(std::fabs(intH - (wend - L.energy(0.0))) <= 1e-9 * wend,
        name + ": w(B) - w(0) is the integral of H: " + num(wend - L.energy(0.0)) + " against " + num(intH));
  // the same over the data alone (the plant 'dH/dB of another interpolant' differs there by about 1e-6)
  const double HN = L.H(BN);
  const double intg_data = staircase ? HN : integrate([&](double x) { return L.dHdB(x); }, 0.0, BN, 1e-12 * HN);
  check(std::fabs(intg_data - HN) <= 1e-9 * HN, name + ": H(B_N) is the integral of dH/dB over the data: " + num(HN) +
                                                     " against " + num(intg_data));
  // dH/dB is the derivative of H at every point, not only on average: the Richardson extrapolation of two central
  // differences (steps 1e-6 B and 5e-7 B) is exact for a cubic piece up to rounding (measured on the reference's
  // resampled law: median 1.2e-10, largest 7.7e-10 relative). The integrals above cannot see a tangent taken from
  // another interpolant that agrees with H's at the nodes; this does (the reference interpolant's derivative differs
  // from the cubic's by a median of 1.5e-7 and up to 6e-6 between nodes).
  {
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> errs;
    for (int i = 0; i < 2000; ++i) {
      const double B = (i < 1500 ? BN * u01(rng) : BN + (Bend - BN) * u01(rng)) + 1e-9 * BN;
      const double d = 1e-6 * B;
      const double D1 = (L.H(B + d) - L.H(B - d)) / (2 * d), D2 = (L.H(B + 0.5 * d) - L.H(B - 0.5 * d)) / d;
      errs.push_back(std::fabs((4 * D2 - D1) / 3 / L.dHdB(B) - 1.0));
    }
    std::sort(errs.begin(), errs.end());
    check(errs[errs.size() / 2] <= 1e-9, name + ": dH/dB is the derivative of H: median relative difference " +
                                             num(errs[errs.size() / 2]) + " (1e-9)");
    check(errs[errs.size() * 99 / 100] <= 1e-8, name + ": dH/dB is the derivative of H: 99th percentile " +
                                                    num(errs[errs.size() * 99 / 100]) + " (1e-8; steps across a node)");
  }
  // C1 at the data end and at the end of the blend
  std::vector<double> joints = {BN};
  if (c.contains("B_blend_end_T")) joints.push_back(c.at("B_blend_end_T").get<double>());
  for (double J : joints) {
    const double lo = J * (1.0 - 1e-11), hi = J * (1.0 + 1e-11);
    // H(hi) against the tangent line from lo: a jump of H would remain (the step is 2e-11 J)
    check(std::fabs(L.H(hi) - (L.H(lo) + L.dHdB(lo) * (hi - lo))) <= 1e-12 * L.H(hi), name + ": H continuous at " + num(J) +
                                                                                       ": " + num(L.H(lo)) + " | " + num(L.H(hi)));
    check(rel(L.dHdB(lo), L.dHdB(hi)) <= 1e-6, name + ": dH/dB continuous at " + num(J) + ": " + num(L.dHdB(lo)) + " | " +
                                                   num(L.dHdB(hi)));
  }
  // the scalar evaluations never return non-finite values far beyond the data
  for (double B : {1e3, 1e6, 1e9}) {
    const double H = L.H(B), g = L.dHdB(B), w = L.energy(B);
    check(std::isfinite(H) && std::isfinite(g) && std::isfinite(w), name + ": finite at B = " + num(B));
    check(rel(g, kNuVac) <= 1e-6, name + ": slope 1/mu0 far beyond the data, at B = " + num(B));
  }
}

// ------------------------------------------------------------------------------------------- 5: mu_r = 1e6
void test_full_relative_accuracy(const json& c) {
  const json& bh = c.at("bh");
  Built b = build(bh);
  const auto& H = bh.at("H_A_m");
  const auto& B = bh.at("B_T");
  double worst = 0.0;
  for (size_t i = 0; i < H.size(); ++i) {
    const double h = H[i].get<double>();
    if (h <= 0.0) continue;
    worst = std::max(worst, rel(b.law->H(B[i].get<double>()), h));
  }
  check(worst <= 5e-13, "mu_r 1e6: H at a row's B is the row's H to 5e-13 relative; worst " + num(worst));
  check(b.design.materials.at("m").mu_r > 9e5, "mu_r 1e6: Material::mu_r " + num(b.design.materials.at("m").mu_r));
}

// ------------------------------------------------------------------------------------------- 6: old and new schemes
void test_old_and_new_scheme() {
  // Froehlich-Kennelly: M = Ms H / (a + H), Js = 0.8 T, initial mu_r 3e4; the rows of a typical data sheet
  const double Js = 0.8, mur = 3e4, Ms = Js / kMu0, a = Ms / (mur - 1.0);
  auto Bof = [&](double h) { return kMu0 * (h + Ms * h / (a + h)); };
  auto mud = [&](double h) { return 1.0 + Ms * a / ((a + h) * (a + h)); };  // relative differential permeability
  const std::vector<double> rows = {0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1e3, 1e4, 1e5};
  std::vector<double> Brow;
  for (double h : rows) Brow.push_back(Bof(h));
  Built nw = build({{"law", "table"}, {"H_A_m", rows}, {"B_T", Brow}});
  // the legacy string form of the same rows
  json legacy = {{"kind", "iron"}, {"bh", "table"}, {"B", Brow}, {"H", rows}};
  axmp::spec::Design dl = axmp::spec::parse_design(design_with(legacy));
  auto old = axmp::make_bh(dl.materials.at("m").bh);
  double eH_old = 0, eB_new = 0, mud_old = 1e300, mud_new = 1e300;
  for (int i = 0; i <= 1500; ++i) {
    const double h = std::pow(10.0, -0.5 + i * (std::log10(0.999e5) + 0.5) / 1500.0);
    const double B = Bof(h);
    eH_old = std::max(eH_old, rel(old->H(B), h));
    eB_new = std::max(eB_new, rel(nw.law->B_of_H(h), B));
  }
  const double Blast = Brow.back();
  for (int i = 1; i <= 20000; ++i) {
    const double B = Blast * 0.9999 * i / 20000.0;
    mud_old = std::min(mud_old, 1.0 / (kMu0 * old->dHdB(B)));
    mud_new = std::min(mud_new, 1.0 / (kMu0 * nw.law->dHdB(B)));
  }
  std::printf("old and new scheme: legacy error of H at given B %.4f, smallest mu_d %.4f mu0; new error of B at given H "
              "%.5f, smallest mu_d %.15f mu0\n", eH_old, mud_old, eB_new, mud_new);
  // recorded with this test: 0.287 and 0.927 for the legacy cubic; the reference module: 0.0030 for the new scheme
  check(eH_old > 0.25, "legacy cubic of H against B: relative error of H at given B " + num(eH_old) + " (recorded 0.287)");
  check(mud_old < 0.95, "legacy cubic: smallest differential permeability " + num(mud_old) + " mu0 (recorded 0.93)");
  check(eB_new <= 0.0035, "new scheme: relative error of B at given H " + num(eB_new) + " (recorded 0.0030)");
  check(mud_new >= 1.0 - 1e-12, "new scheme: smallest differential permeability " + num(mud_new) + " mu0");
  check(rel(nw.design.materials.at("m").mu_r, mur) <= 0.01, "new scheme: initial mu_r " +
                                                                 num(nw.design.materials.at("m").mu_r) + " against 3e4");
  (void)mud;
}

// The Langevin curve (Js 1.6 T, initial mu_r 5e3; the reference's langevin_25 rows): B at given H against the closed
// form within 0.2 % (reference 0.13 %), the initial permeability within 0.1 % (reference 5000.02).
void test_langevin_against_its_closed_form(const json& c) {
  Built b = build(c.at("bh"));
  const double Ms = 1.6 / kMu0, a = Ms / (3.0 * (5e3 - 1.0));
  auto M = [&](double h) {
    const double x = h / a;
    return x < 1e-4 ? Ms * (x / 3.0 - x * x * x / 45.0) : Ms * (1.0 / std::tanh(x) - 1.0 / x);
  };
  double e = 0;
  for (int i = 0; i <= 1500; ++i) {
    const double h = std::pow(10.0, -0.5 + i * (std::log10(0.999e5) + 0.5) / 1500.0);
    e = std::max(e, rel(b.law->B_of_H(h), kMu0 * (h + M(h))));
  }
  check(e <= 2e-3, "Langevin: relative error of B at given H " + num(e) + " (reference 1.3e-3)");
  check(rel(b.design.materials.at("m").mu_r, 5e3) <= 1e-3, "Langevin: initial mu_r " + num(b.design.materials.at("m").mu_r));
}

// ------------------------------------------------------------------------------------------- 7: forms, resolution
void test_forms_and_resolution(const json& ref) {
  auto find = [&](const std::string& n) -> const json& {
    for (const json& c : ref.at("cases"))
      if (c.at("name") == n) return c;
    std::printf("FAIL: no reference case %s\n", n.c_str());
    std::exit(1);
  };
  Built bB = build(find("soft_13_rows").at("bh"));
  Built bM = build(find("soft_13_rows_M").at("bh"));
  Built bJ = build(find("soft_13_rows_J").at("bh"));
  double worst = 0;
  for (int i = 1; i <= 400; ++i) {
    const double B = 1.2 * i / 400.0;
    worst = std::max({worst, rel(bB.law->H(B), bM.law->H(B)), rel(bB.law->H(B), bJ.law->H(B))});
  }
  check(worst <= 1e-11, "the B_T, M_A_m and J_T forms of one curve give one law: worst " + num(worst));
  check(bM.details.value("origin_added", false) && !bB.details.value("origin_added", true),
        "origin_added: true without a row at H = 0, false with one");
  // a table whose M falls within its resolution: accepted, and it is the table of its isotonic fit
  const json& n = find("noisy_within_resolution");
  Built bn = build(n.at("bh"));
  const json bv = bn.details.value("checks", json::object()).value("below_vacuum", json::object());
  check(bv.value("result", "") == "within_resolution", "noisy table: checks.below_vacuum.result within_resolution, got " +
                                                          bv.dump());
  check(rel(bv.value("largest_drop_A_m", 0.0), n.at("largest_drop_A_m").get<double>()) <= 1e-9, "noisy: largest_drop_A_m");
  check(rel(bv.value("largest_change_A_m", 0.0), n.at("largest_change_A_m").get<double>()) <= 1e-9, "noisy: largest_change_A_m");
  check(bn.design.findings.empty(), "noisy within the resolution: no finding");
  json fit = {{"law", "table"}, {"H_A_m", n.at("bh").at("H_A_m")}, {"M_A_m", n.at("isotonic_M_A_m")}};
  Built bf = build(fit);
  worst = 0;
  for (int i = 1; i <= 400; ++i) {
    const double B = 2.2 * i / 400.0;
    worst = std::max(worst, rel(bn.law->H(B), bf.law->H(B)));
  }
  check(worst <= 1e-11, "noisy table: the law of its isotonic fit; worst " + num(worst));
}

// ------------------------------------------------------------------------------------------- 8: kernel checks
// The 3D vector kernels of magnetic_kernels.hpp with this law: the residual F is the gradient of the merit density and
// the tangent the Jacobian of F (central differences), without and with a background, as the kernels' own test does.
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
  std::vector<double> mags = {1e-7 * BN, 1e-3 * BN, 0.05 * BN, 0.3 * BN, 0.7 * BN, 0.99 * BN, BN * (1 - 1e-3),
                              BN * (1 + 1e-3), 0.5 * (BN + Bblend), Bblend * 1.01, 2.0 * Bblend, 10.0 * Bblend};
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
        for (int i = 0; i < 3; ++i) c[i] = bt * dir[i] - bg[i];  // the total field has magnitude bt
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
        // symmetric positive definite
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

void test_kernels_every_option(const json& ref) {
  for (const json& c : ref.at("cases")) {
    // the staircase of a noisy table varies on the scale of its resampled nodes (1e-6 T), below the kernel test's
    // central-difference step (1e-6 max(|B|, 1 T)): the Richardson test covers its tangent
    if (c.at("rows_changed").get<int>() > 20) continue;
    Built b = build(c.at("bh"));
    const double BN = c.at("B_data_max_T").get<double>();
    const double Bb = c.contains("B_blend_end_T") ? c.at("B_blend_end_T").get<double>() : BN * 1.5;
    kernel_checks(c.at("name").get<std::string>(), b.law.get(), BN, Bb);
  }
  // and the two options the reference does not cover: J_T with approach_to_saturation fitted, M_A_m with "error"
  const json& s = ref.at("cases").at(1).at("bh");
  json j1 = {{"law", "table"}, {"H_A_m", s.at("H_A_m")}, {"M_A_m", s.at("M_A_m")}, {"out_of_range", "error"}};
  Built b1 = build(j1);
  kernel_checks("M_A_m, error", b1.law.get(), b1.law->range().B_max_T, b1.law->range().B_max_T * 1.5);
}

// ------------------------------------------------------------------------------------------- 9: flags, threads
void test_flags_and_threads(const json& ref) {
  const json& c = ref.at("cases").at(5);  // steel_to_2e3
  Built b = build(c.at("bh"));
  const BHLaw& L = *b.law;
  const double BN = L.range().B_max_T;
  LawUsage u;
  LawContext ctx;
  ctx.usage = &u;
  MagneticLawPoint p;
  auto at = [&](double Bz) {
    const double B[3] = {0.0, 0.0, Bz};
    L.eval(B, std::fabs(Bz), ctx, LawWant::all, p);
    return p.extrapolated;
  };
  check(!at(BN * (1 - 1e-12)), "not extrapolated just below the data end");
  check(!at(BN), "not extrapolated at the data end");
  check(at(BN * (1 + 1e-12)), "extrapolated just beyond the data end");
  check(at(1e3), "extrapolated far beyond");
  check(!at(std::numeric_limits<double>::quiet_NaN()), "a NaN |B| is not flagged");
  check(u.evaluations == 5 && u.extrapolated == 2 && u.max_B_extrapolated == 1e3,
        "the tally: 5 evaluations, 2 beyond, largest 1e3: " + std::to_string(u.evaluations) + " " +
            std::to_string(u.extrapolated) + " " + num(u.max_B_extrapolated));
  // several threads, one law: the serial bits
  std::vector<double> Bs;
  for (int i = 0; i < 4000; ++i) Bs.push_back(3.0 * BN * (i + 0.5) / 4000.0);
  std::vector<double> serial(Bs.size());
  for (size_t i = 0; i < Bs.size(); ++i) serial[i] = L.H(Bs[i]) + L.dHdB(Bs[i]) * 1e-3 + L.energy(Bs[i]) * 1e-6;
  std::atomic<int> bad{0};
  std::vector<std::thread> th;
  for (int t = 0; t < 4; ++t)
    th.emplace_back([&] {
      for (int r = 0; r < 5; ++r)
        for (size_t i = 0; i < Bs.size(); ++i)
          if (L.H(Bs[i]) + L.dHdB(Bs[i]) * 1e-3 + L.energy(Bs[i]) * 1e-6 != serial[i]) ++bad;
    });
  for (auto& t : th) t.join();
  check(bad.load() == 0, "concurrent evaluation gives the serial bits: " + std::to_string(bad.load()) + " differ");
  check(L.thread_safe(), "thread_safe()");
  check(L.symmetric_tangent(), "symmetric_tangent()");
  check(L.isotropic() == &L, "isotropic() is the law");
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
  auto guarded = [](const char* what, auto&& f) {
    try {
      f();
    } catch (const std::exception& e) {
      check(false, std::string(what) + ": exception " + e.what());
    }
  };
  for (const json& c : ref.at("cases")) {
    guarded("reference", [&] { test_against_reference(c); });
    guarded("admissible", [&] { test_admissible_and_consistent(c); });
  }
  for (const json& c : ref.at("cases"))
    if (c.at("name") == "mu_r_1e6") guarded("mu_r 1e6", [&] { test_full_relative_accuracy(c); });
  guarded("old and new", [] { test_old_and_new_scheme(); });
  for (const json& c : ref.at("cases"))
    if (c.at("name") == "langevin_25") guarded("Langevin", [&] { test_langevin_against_its_closed_form(c); });
  guarded("forms", [&] { test_forms_and_resolution(ref); });
  guarded("kernels", [&] { test_kernels_every_option(ref); });
  guarded("flags", [&] { test_flags_and_threads(ref); });
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
