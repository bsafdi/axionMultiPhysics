// Magnetic-law plug-ins: the C interface (axionmultiphysics/magnetic_law_plugin.h) and the loader
// (axionmultiphysics/magnetic_law_plugin.hpp), with the test plug-ins built from cpp/tests/plugins (variants.txt).
//   1. the interface: every struct begins with its size; the members read only when the descriptor's size covers them
//      come after the core, in the stated order, with the stated types (the H-driven entry with its prototype, the
//      co-energy declaration, the state size); the C masks equal the C++ ones;
//   2. laws that load: their report (kind, declarations, the measured defects of the checks below their tolerances),
//      the isotropic view of a law declared isotropic and of no other, the declarations as the C++ law states them;
//      a descriptor of the core only (with values beyond its size that must not be read) and one larger than the
//      host's load; the host passes the version-1 structs (the plug-in counts any other size);
//   3. the knee plug-in against the built-in knee law, bit for bit: the scalar law, nu, dnu/d(B^2), nu0, B_of_H, the
//      vector evaluation (every want mask, both ways of computing |B|) and every pointwise kernel of the static engines
//      with and without a background; the same law through the vector entry only;
//   4. refusals, each with the code law.plugin_refused, the name of the failed check and the measured defect: a file
//      that is no library, a missing entry, a descriptor too small, another version, inconsistent declarations,
//      reserved members set, a failed create, an invalid data end, a pinned SHA-256 that differs (checked before the
//      library is opened), non-finite values or a failure status on the sample, H(0) != 0, a wrong tangent, a wrong
//      energy, a non-symmetric tangent declared symmetric, dH/dB above 1/mu0 or not positive, and the thread-safety
//      declaration; tolerances bracketed by a defect just below and one far above them;
//   5. threads: a law without the declaration is refused when the solve may run several threads and loads on one; a
//      law that declares it but is not thread safe is caught by a concurrent pass; a thread-safe law evaluated from
//      several threads gives the serial bits;
//   6. lifetime: one create and one destroy per law, the library unloaded with the last law made from it, two laws of
//      one library independent;
//   7. a law that is not finite beyond its checked sample: its values there are NaN (a failure status included), and
//      B_of_H returns NaN instead of a finite value whose H is not finite, also for a law constant beyond the sample
//      (where the bracketing would never end); B_of_H of an admissible law keeps its bits.
// Bit-for-bit comparisons are made where the compiler contracts no multiply-add (x86-64 without -march, the reference
// platform; the plug-ins are compiled with -ffp-contract=off); elsewhere to a few ulp.
#include <dlfcn.h>
#include <link.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "../src/magnetic_kernels.hpp"
#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/magnetic_law_plugin.h"
#include "axionmultiphysics/magnetic_law_plugin.hpp"
#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/units.hpp"

using axmp::BHLaw;
using axmp::KneeBH;
using axmp::LawContext;
using axmp::LawUsage;
using axmp::LawWant;
using axmp::MagneticLaw;
using axmp::MagneticLawPoint;
using json = nlohmann::json;
namespace mk = axmp::magnetic;

// ------------------------------------------------------------------------------------------------ 1. the interface
static_assert(offsetof(axmp_magnetic_law_v1, size) == 0 && offsetof(axmp_law_context_v1, size) == 0 &&
                  offsetof(axmp_magnetic_law_point_v1, size) == 0 && offsetof(axmp_law_parameters_v1, size) == 0 &&
                  offsetof(axmp_magnetic_colaw_point_v1, size) == 0,
              "every struct of the boundary begins with its size");
static_assert(std::is_same_v<decltype(axmp_magnetic_law_v1::size), size_t>, "");
static_assert(AXMP_MAGNETIC_LAW_V1_CORE_SIZE == offsetof(axmp_magnetic_law_v1, coenergy),
              "the core ends where the members read only when the size covers them begin");
static_assert(offsetof(axmp_magnetic_law_v1, evaluate_isotropic) < offsetof(axmp_magnetic_law_v1, coenergy) &&
                  offsetof(axmp_magnetic_law_v1, coenergy) < offsetof(axmp_magnetic_law_v1, state_size) &&
                  offsetof(axmp_magnetic_law_v1, state_size) < offsetof(axmp_magnetic_law_v1, evaluate_H) &&
                  offsetof(axmp_magnetic_law_v1, evaluate_H) < offsetof(axmp_magnetic_law_v1, reserved),
              "the reserved slot: co-energy declaration, state size, H-driven entry, then the reserved entries");
static_assert(std::is_same_v<decltype(axmp_magnetic_law_v1::coenergy), int>, "");
static_assert(std::is_same_v<decltype(axmp_magnetic_law_v1::state_size), size_t>, "");
static_assert(std::is_same_v<decltype(axmp_magnetic_law_v1::evaluate_H),
                             int (*)(const void*, const double*, double, const axmp_law_context_v1*, unsigned, double,
                                     int, const double*, axmp_magnetic_colaw_point_v1*)>,
              "the H-driven entry: the prototype of the scalar-potential design, with the instance first");
static_assert(std::is_same_v<decltype(axmp_magnetic_law_v1::evaluate),
                             int (*)(const void*, const double*, double, const axmp_law_context_v1*, unsigned,
                                     axmp_magnetic_law_point_v1*)>,
              "");
static_assert(std::is_same_v<decltype(axmp_magnetic_law_v1::evaluate_isotropic),
                             int (*)(const void*, double, unsigned, double*)>,
              "");
static_assert(std::is_same_v<decltype(axmp_magnetic_colaw_point_v1::B), double[3]> &&
                  std::is_same_v<decltype(axmp_magnetic_colaw_point_v1::dBdH), double[9]> &&
                  std::is_same_v<decltype(axmp_magnetic_colaw_point_v1::wco), double> &&
                  std::is_same_v<decltype(axmp_magnetic_colaw_point_v1::evaluations), int>,
              "the H-driven point of the scalar-potential design");
static_assert(std::is_same_v<decltype(axmp_magnetic_law_point_v1::dHdB), double[9]>, "row-major, plain C");
static_assert(sizeof(axmp_magnetic_law_v1::reserved) / sizeof(void*) == 4, "");
static_assert(AXMP_LAW_WANT_H == LawWant::H && AXMP_LAW_WANT_TANGENT == LawWant::tangent &&
                  AXMP_LAW_WANT_ENERGY == LawWant::energy && AXMP_LAW_WANT_ALL == LawWant::all,
              "one meaning of the want mask on both sides");
static_assert(AXMP_LAW_THREAD_SAFE == 1u && AXMP_LAW_SYMMETRIC_TANGENT == 2u && AXMP_LAW_ISOTROPIC == 4u, "");
static_assert(AXMP_MAGNETIC_LAW_ABI_VERSION == 1u, "");
static_assert(std::is_same_v<decltype(axmp::PluginLoadOptions::threads), int> &&
                  std::is_same_v<decltype(axmp::PluginLoadOptions::sha256), std::string>,
              "");
static_assert(std::is_same_v<decltype(&axmp::load_magnetic_law_plugin),
                             std::shared_ptr<const MagneticLaw> (*)(const std::string&, const json&,
                                                                    const axmp::PluginLoadOptions&)>,
              "the loader the engines call");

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
    if (failures < 60) std::printf("FAIL: %s\n", what.c_str());
    std::fflush(stdout);  // a hang later (a plant that never returns) must not swallow the lines before it
    ++failures;
  }
}
std::uint64_t bits(double x) {
  std::uint64_t u;
  std::memcpy(&u, &x, sizeof u);
  return u;
}
bool same(double a, double b) {
  if (kBitwise) return bits(a) == bits(b);
  if (a == b || (std::isnan(a) && std::isnan(b))) return true;
  const double m = std::max(std::fabs(a), std::fabs(b));
  return std::fabs(a - b) <= 4 * (std::nextafter(m, std::numeric_limits<double>::infinity()) - m);
}
bool same_iterated(double a, double b) {
  if (kBitwise) return bits(a) == bits(b);
  return std::fabs(a - b) <= 1e-12 * std::fabs(b);
}
std::string num(double x) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}
const double mu0 = axmp::units::mu0;
const double nu_vac = 1.0 / mu0;
const double kInf = std::numeric_limits<double>::infinity();

// ------------------------------------------------------------------------------------------------ plug-ins
std::string plugin_dir() {
#ifdef AXMP_TEST_PLUGIN_DIR
  return AXMP_TEST_PLUGIN_DIR;
#else
  const char* d = std::getenv("AXMP_TEST_PLUGIN_DIR");
  return d ? d : "test_plugins";
#endif
}
std::string lib(const std::string& name) { return plugin_dir() + "/libaxmp_test_law_" + name + ".so"; }

// A handle of the loaded copy of a library, or nullptr. The loader maps a sealed copy of the file's bytes, named
// /proc/self/fd/<n> (its target "/memfd:axmp-plugin:<file name> (deleted)"), or, without memfd, a private copy
// <dir>/axmp-plugin-XXXXXX/<file name>; a library opened by its own path is found by that path.
void* loaded_handle(const std::string& path) {
  const std::string base = path.substr(path.find_last_of('/') + 1);
  struct Find {
    std::string memfd, copy, found;
  } f{"/memfd:axmp-plugin:" + base + " (deleted)", "/" + base, ""};
  dl_iterate_phdr(
      [](dl_phdr_info* info, size_t, void* p) {
        Find* f = static_cast<Find*>(p);
        const std::string name = info->dlpi_name ? info->dlpi_name : "";
        if (name.rfind("/proc/self/fd/", 0) == 0) {
          char buf[4096];
          const ssize_t n = readlink(name.c_str(), buf, sizeof buf - 1);
          if (n > 0 && std::string(buf, static_cast<size_t>(n)) == f->memfd) f->found = name;
        } else if (name.find("/axmp-plugin-") != std::string::npos && name.size() > f->copy.size() &&
                   name.compare(name.size() - f->copy.size(), f->copy.size(), f->copy) == 0) {
          f->found = name;
        }
        return f->found.empty() ? 0 : 1;
      },
      &f);
  return dlopen((f.found.empty() ? path : f.found).c_str(), RTLD_NOW | RTLD_NOLOAD);
}
// whether the library is loaded in this process now (it is never opened by this test except through the loader)
bool loaded(const std::string& path) {
  void* h = loaded_handle(path);
  if (!h) return false;
  dlclose(h);
  return true;
}
// the counters of a loaded test plug-in (see test_law_plugin.c); empty when it is not loaded
std::vector<long long> stats(const std::string& path) {
  void* h = loaded_handle(path);
  if (!h) return {};
  using F = void (*)(long long*);
  auto f = reinterpret_cast<F>(dlsym(h, "axmp_test_law_stats"));
  std::vector<long long> out(11, -1);
  if (f) f(out.data());
  dlclose(h);
  return out;
}
enum Stat { kEval, kEngineEval, kMaxConc, kEngineMaxConc, kThreads, kEngineThreads, kHslot, kCtxBad, kPointBad,
            kCreates, kDestroys };

struct Outcome {
  std::shared_ptr<const MagneticLaw> law;
  bool refused = false;
  std::string code, what, where;
  json details;
};

Outcome load(const std::string& name, const json& params = json::object(), int threads = 1,
             const std::string& sha256 = "") {
  Outcome o;
  axmp::PluginLoadOptions opt;
  opt.threads = threads;
  opt.sha256 = sha256;
  try {
    o.law = axmp::load_magnetic_law_plugin(lib(name), params, opt);
  } catch (const axmp::Error& e) {
    o.refused = true;
    o.code = e.code();
    o.what = e.what();
    o.where = e.where();
    try {
      o.details = e.details().empty() ? json() : json::parse(e.details());
    } catch (...) {
      o.details = json();
    }
  } catch (const std::exception& e) {
    o.refused = true;
    o.what = std::string("not an axmp::Error: ") + e.what();
  }
  return o;
}

double jnum(const json& j, const char* k) {
  return j.is_object() && j.contains(k) && j[k].is_number() ? j[k].get<double>()
                                                              : std::numeric_limits<double>::quiet_NaN();
}

// a refusal with its check; `more` inspects the details
void expect_refused(const std::string& label, const Outcome& o, const std::string& check_name,
                    const std::function<void(const json&)>& more = nullptr) {
  check(o.refused, label + ": refused");
  if (!o.refused) return;
  check(o.code == "law.plugin_refused", label + ": code law.plugin_refused, got '" + o.code + "' (" + o.what + ")");
  check(o.details.is_object(), label + ": details are a JSON object");
  if (!o.details.is_object()) return;
  check(o.details.value("check", "") == check_name,
        label + ": check '" + check_name + "', got '" + o.details.value("check", std::string("?")) + "' (" + o.what +
            ")");
  check(o.details.value("library", "").find("libaxmp_test_law_") != std::string::npos, label + ": details.library");
  check(!o.what.empty(), label + ": a message");
  if (more) more(o.details);
}

// --------------------------------------------------------------------- the built-in knee law, verbatim B_of_H
// BHLaw::B_of_H as it was before plug-ins (materials.cpp), on the law's own H and dHdB: admissible laws keep its bits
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

// |B| values: zero, the branch points of nu and dnu/d(B^2), the knee and its neighbours, log-uniform 1e-8 .. 1e3 T
std::vector<double> magnitudes(double Bsat, unsigned seed) {
  std::vector<double> v = {0.0, 1e-300, 1e-13, 1e-12, std::nextafter(1e-12, 0.0), std::nextafter(1e-12, 1.0),
                           1e-9, std::nextafter(1e-9, 0.0), std::nextafter(1e-9, 1.0), 1e-6, 0.5, 1.0, 1.4999,
                           Bsat, std::nextafter(Bsat, 0.0), std::nextafter(Bsat, 10.0), 2.0, 3.0, 99.0, 150.0, 1e3};
  std::mt19937_64 g(seed);
  std::uniform_real_distribution<double> u(-8.0, 3.0);
  for (int i = 0; i < 600; ++i) v.push_back(std::pow(10.0, u(g)));
  return v;
}

double scaled_norm(const double v[3]) {  // MFEM's Vector::Norml2, as the 3D engine computes |B|
  double scale = 0.0, sum = 0.0;
  for (int i = 0; i < 3; ++i) {
    if (v[i] == 0.0) continue;
    const double a = std::fabs(v[i]);
    if (scale <= a) {
      const double q = scale / a;
      sum = 1.0 + sum * q * q;
      scale = a;
    } else {
      const double q = a / scale;
      sum += q * q;
    }
  }
  return scale * std::sqrt(sum);
}

void compare_points(const std::string& label, const MagneticLawPoint& a, const MagneticLawPoint& b, unsigned want) {
  bool ok = a.extrapolated == b.extrapolated;
  if (want & LawWant::H)
    for (int i = 0; i < 3; ++i) ok = ok && same(a.H[i], b.H[i]);
  if (want & LawWant::tangent)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) ok = ok && same(a.dHdB[i][j], b.dHdB[i][j]);
  if (want & LawWant::energy) ok = ok && same(a.w, b.w);
  check(ok, label);
}

// --------------------------------------------------------------------------------- 3. the knee, bit for bit
void knee_bit_for_bit(const std::string& variant, double mur, double Bsat, unsigned seed) {
  const std::string label = variant + "(mu_r=" + num(mur) + ", B_sat=" + num(Bsat) + ")";
  Outcome o = load(variant, {{"mu_r", mur}, {"B_sat_T", Bsat}});
  check(!o.refused, label + ": loads (" + o.what + ")");
  if (o.refused) return;
  const KneeBH ref(mur, Bsat);
  const MagneticLaw& law = *o.law;
  const BHLaw* iso = law.isotropic();
  const bool vector_only = variant == "knee_vector";
  check(vector_only ? iso == nullptr : iso != nullptr,
        label + ": the isotropic view exists exactly for a law declared isotropic");
  check(std::isinf(law.range().B_max_T), label + ": no data end unless the plug-in declares one");
  check(law.symmetric_tangent() && law.thread_safe(), label + ": the declarations");
  const std::vector<double> Bs = magnitudes(Bsat, seed);
  if (iso) {
    check(same(iso->nu0(), ref.nu0()), label + ": nu0");
    for (double b : Bs) {
      const std::string at = label + " at |B|=" + num(b);
      check(same(iso->H(b), ref.H(b)), at + ": H");
      check(same(iso->dHdB(b), ref.dHdB(b)), at + ": dH/dB");
      check(same(iso->energy(b), ref.energy(b)), at + ": energy");
      check(same(iso->nu(b), ref.nu(b)), at + ": nu");
      check(same(iso->dnu_dB2(b), ref.dnu_dB2(b)), at + ": dnu/d(B^2)");
      const double h = ref.H(b);
      check(same_iterated(iso->B_of_H(h), ref.B_of_H(h)), at + ": B_of_H(H(B))");
      check(same_iterated(iso->B_of_H(h), frozen_B_of_H(ref, h)), at + ": B_of_H keeps its arithmetic");
    }
  }
  // the vector evaluation: random directions, both |B| computations, every want mask
  std::mt19937_64 g(seed + 1);
  std::normal_distribution<double> n(0.0, 1.0);
  LawContext ctx;
  for (size_t k = 0; k < Bs.size(); ++k) {
    double d[3] = {n(g), n(g), n(g)};
    const double dn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    double B[3];
    for (int i = 0; i < 3; ++i) B[i] = Bs[k] * d[i] / dn;
    if (k % 7 == 0) B[1] = B[2] = 0.0;  // along an axis, with signed zeros
    if (k % 11 == 0) B[2] = -0.0;
    for (double Bn : {std::sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]), scaled_norm(B)}) {
      for (unsigned want = 1; want <= 7; ++want) {
        MagneticLawPoint a{}, r{};
        law.eval(B, Bn, ctx, want, a);
        ref.eval(B, Bn, ctx, want, r);
        compare_points(label + ": eval at " + num(Bn) + " T want " + std::to_string(want), a, r, want);
      }
    }
    if (!iso) continue;
    // the pointwise kernels of the static engines, with and without a background
    const double c[3] = {B[0], B[1], B[2]}, bg[3] = {0.3 * B[2] - 0.1, 0.2, 1.1 * B[0] + 0.05};
    const double cn = scaled_norm(c);
    for (const double* Bbg : {static_cast<const double*>(nullptr), bg}) {
      double F1[3], F2[3], K1[3][3], K2[3][3], S1[3][3], S2[3][3];
      mk::flux_3d(iso, 0.0, c, cn, Bbg, F1);
      mk::flux_3d(&ref, 0.0, c, cn, Bbg, F2);
      mk::tangent_3d(iso, 0.0, c, cn, Bbg, false, K1);
      mk::tangent_3d(&ref, 0.0, c, cn, Bbg, false, K2);
      mk::tangent_3d(iso, 0.0, c, cn, Bbg, true, S1);
      mk::tangent_3d(&ref, 0.0, c, cn, Bbg, true, S2);
      bool ok = same(mk::secant_nu_3d(iso, 0.0, c, cn, Bbg), mk::secant_nu_3d(&ref, 0.0, c, cn, Bbg)) &&
                same(mk::energy_density_3d(iso, 0.0, c, cn, cn * cn, Bbg),
                     mk::energy_density_3d(&ref, 0.0, c, cn, cn * cn, Bbg));
      for (int i = 0; i < 3; ++i) {
        ok = ok && same(F1[i], F2[i]);
        for (int j = 0; j < 3; ++j) ok = ok && same(K1[i][j], K2[i][j]) && same(S1[i][j], S2[i][j]);
      }
      const mk::Point2D p1 = mk::point_2d(iso, 0.0, c[0], c[1], std::sqrt(c[0] * c[0] + c[1] * c[1]), Bbg);
      const mk::Point2D p2 = mk::point_2d(&ref, 0.0, c[0], c[1], std::sqrt(c[0] * c[0] + c[1] * c[1]), Bbg);
      ok = ok && same(p1.nu, p2.nu) && same(p1.dnu, p2.dnu) && same(p1.w, p2.w) && same(p1.Br, p2.Br);
      check(ok, label + ": kernels at |B|=" + num(Bs[k]) + (Bbg ? " with a background" : ""));
    }
  }
  // the host passed the version-1 structs on every call
  const std::vector<long long> s = stats(lib(variant));
  check(s.size() == 11 && s[kCtxBad] == 0 && s[kPointBad] == 0,
        label + ": the host passes the version-1 context and point (not its own objects)");
  check(s.size() == 11 && s[kHslot] == 0, label + ": a version-1 host never calls the H-driven entry");
}

// ---------------------------------------------------------------------------------------------- 2. reports
void report_of_a_loaded_law() {
  Outcome o = load("knee", {{"mu_r", 1000.0}, {"B_sat_T", 1.5}});
  check(!o.refused, "knee loads: " + o.what);
  if (o.refused) return;
  const axmp::LawReport r = o.law->report();
  check(r.kind == "plugin" && r.isotropic && r.symmetric_tangent, "report: kind plugin, isotropic, symmetric");
  const json& d = r.details;
  check(d.value("form", "") == "plugin", "report: details.form plugin");
  check(d.value("library", "").find("libaxmp_test_law_knee.so") != std::string::npos, "report: the library");
  check(d.value("name", "") == "test knee law" && d.value("version", "") == "test 1", "report: name and version");
  check(d.value("abi_version", 0) == 1 && d.value("descriptor_size", 0) == static_cast<int>(sizeof(axmp_magnetic_law_v1)),
        "report: abi_version 1 and the descriptor's size");
  check(d.contains("sha256") && d["sha256"].is_string() && d["sha256"].get<std::string>().size() == 64,
        "report: the library's SHA-256");
  check(d.contains("flags") && d["flags"].value("thread_safe", false) && d["flags"].value("symmetric_tangent", false) &&
            d["flags"].value("isotropic", false),
        "report: the declared flags");
  check(d.value("coenergy", true) == false && d.value("state_size", 1) == 0 && d.value("evaluate_H", true) == false,
        "report: the reserved slot (absent)");
  check(d.contains("parameters") && d["parameters"].value("mu_r", 0.0) == 1000.0, "report: the parameters");
  check(d.contains("B_max_T") && d["B_max_T"].is_null(), "report: no data end (null)");
  const json c = d.value("checks", json::object());
  const json s = c.value("sample", json::object());
  check(jnum(s, "B_min_T") == 1e-6 && jnum(s, "B_max_T") == 100.0 && jnum(s, "per_decade") == 25 &&
            jnum(s, "points") == 202,
        "report: the sample (0, then 1e-6 to 100 T, 25 per decade)");
  for (const char* k : {"tangent", "energy"}) {
    const json t = c.value(k, json::object());
    check(jnum(t, "tolerance") == 1e-6 && jnum(t, "max") >= 0 && jnum(t, "max") <= 1e-8,
          std::string("report: checks.") + k + " measured (max " + num(jnum(t, "max")) + ") and its tolerance 1e-6");
  }
  check(c.contains("admissibility") && c.contains("thread_safety") && c.contains("isotropic_consistency"),
        "report: admissibility, thread safety, the agreement of the two entries");

  // a smooth law loads with a margin on the derivative checks (no false refusal of a curved law)
  for (double sharp : {1.0, 0.999}) {
    for (double mur : {1e3, 1e5}) {
      Outcome sm = load("knee", {{"smooth_Js_T", 1.8}, {"mu_r", mur}, {"sharpness", sharp}});
      check(!sm.refused, "a smooth law (mu_r " + num(mur) + ", sharpness " + num(sharp) + ") loads: " + sm.what);
      if (sm.refused) continue;
      const json c2 = sm.law->report().details["checks"];
      const double mt = jnum(c2["tangent"], "max"), me = jnum(c2["energy"], "max");
      // measured with the private reference loader: at most 1.5e-8 (the test law's own rounding of H and w near
      // x = k B = 0.01, a few 1e-12 relative, divided by the step); a defect of 1e-5 measures 1e-5
      check(mt <= 1e-7 && me <= 1e-7,
            "a smooth law: the derivative checks measure " + num(mt) + ", " + num(me) + " (at least 10 below 1e-6)");
    }
  }
  // the declarations of laws that are not isotropic
  Outcome v = load("knee_vector");
  check(!v.refused && v.law && !v.law->isotropic() && v.law->symmetric_tangent() && v.law->thread_safe() &&
            !v.law->report().isotropic,
        "knee_vector: loads, not isotropic, symmetric, thread safe: " + v.what);
  if (!v.refused) {
    const json s13 = v.law->report().details["checks"].value("sample", json::object());
    check(jnum(s13, "directions") == 13, "knee_vector: 13 directions on the sample");
  }
  Outcome t = load("tensor");
  check(!t.refused && t.law && !t.law->isotropic() && t.law->symmetric_tangent(), "tensor: loads: " + t.what);
  Outcome a = load("tensor_asym");
  check(!a.refused && a.law && !a.law->symmetric_tangent() && !a.law->isotropic(),
        "tensor_asym (declared non-symmetric): loads, symmetric_tangent() false: " + a.what);
  if (!a.refused) {
    const json c2 = a.law->report().details["checks"];
    check(c2.contains("energy") && c2["energy"].value("skipped", "") != "",
          "tensor_asym: the energy check is skipped (no potential), and said so");
  }
  // the tensor law's values pass through the boundary unchanged (H = (S + K) B / mu0, row-major tangent)
  if (!a.refused) {
    const double B[3] = {0.3, -0.2, 0.7};
    MagneticLawPoint p{};
    a.law->eval(B, std::sqrt(0.09 + 0.04 + 0.49), LawContext{}, LawWant::all, p);
    const double S[3][3] = {{1e-3, 2e-4, 0.0}, {2e-4, 2e-3, 1e-4}, {0.0, 1e-4, 5e-3}};
    const double K[3][3] = {{0.0, 1e-3, 0.0}, {-1e-3, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
      double h = 0;
      for (int j = 0; j < 3; ++j) {
        ok = ok && std::fabs(p.dHdB[i][j] - (S[i][j] + K[i][j]) / mu0) <= 1e-15 * nu_vac;
        h += (S[i][j] + K[i][j]) / mu0 * B[j];
      }
      ok = ok && std::fabs(p.H[i] - h) <= 1e-12 * std::fabs(h) + 1e-9;
    }
    check(ok && !p.extrapolated, "tensor_asym: dHdB[i][j] = dH_i/dB_j (row-major), H, through the boundary");
  }
  // descriptors of other sizes; the reserved slot
  Outcome core = load("knee_core_only");
  check(!core.refused, "a descriptor of the core only loads: " + core.what);
  if (!core.refused) {
    const json d2 = core.law->report().details;
    check(d2.value("descriptor_size", 0) == static_cast<int>(AXMP_MAGNETIC_LAW_V1_CORE_SIZE) &&
              d2.value("coenergy", true) == false && d2.value("state_size", 1) == 0 &&
              d2.value("evaluate_H", true) == false,
          "a descriptor of the core only: nothing beyond its size is read (coenergy, state_size, evaluate_H)");
  }
  Outcome big = load("knee_big");
  check(!big.refused, "a descriptor larger than the host's loads: " + big.what);
  Outcome st = load("knee_state");
  check(!st.refused && st.law && st.law->report().details.value("state_size", 0) == 3,
        "a law declaring state loads (the engines refuse it): " + st.what);
  Outcome hs = load("knee_hslot");
  check(!hs.refused && hs.law && hs.law->report().details.value("evaluate_H", false) == true &&
            hs.law->report().details.value("coenergy", false) == true,
        "the H-driven entry and the co-energy declaration are read and reported: " + hs.what);
  if (!hs.refused) {
    const BHLaw* iso = hs.law->isotropic();
    for (double h : {10.0, 1e3, 1e6}) (void)(iso ? iso->B_of_H(h) : 0.0);
    const std::vector<long long> s2 = stats(lib("knee_hslot"));
    check(s2.size() == 11 && s2[kHslot] == 0, "the H-driven entry is not called by this version of the host");
  }
  // a finite data end: the flag and the tally, as for a built-in law
  Outcome e = load("knee", {{"B_max_T", 2.0}});
  check(!e.refused && e.law->range().B_max_T == 2.0, "B_max_T from create is the law's range: " + e.what);
  if (!e.refused) {
    LawUsage u;
    LawContext ctx;
    ctx.usage = &u;
    MagneticLawPoint p{};
    const double B1[3] = {0.0, 0.0, 1.5}, B2[3] = {0.0, 2.5, 0.0};
    e.law->eval(B1, 1.5, ctx, LawWant::H, p);
    check(!p.extrapolated, "inside the data: not extrapolated");
    e.law->eval(B2, 2.5, ctx, LawWant::H, p);
    check(p.extrapolated && u.evaluations == 2 && u.extrapolated == 1 && u.max_B_extrapolated == 2.5,
          "beyond the data: flagged and tallied by the caller's tally");
    const json r2 = e.law->report().details;
    check(jnum(r2, "B_max_T") == 2.0 && jnum(r2["checks"]["sample"], "B_max_T") == 100.0,
          "report: B_max_T 2; the sample still reaches 100 T (4 B_max_T is below it)");
  }
  Outcome far = load("knee", {{"B_max_T", 60.0}});
  check(!far.refused && jnum(far.law->report().details["checks"]["sample"], "B_max_T") >= 240.0,
        "the sample reaches 4 B_max_T when that is beyond 100 T: " + far.what);
}

// --------------------------------------------------------------------------------------------- 4. refusals
void refusals() {
  // the library and its descriptor
  {
    Outcome o;
    axmp::PluginLoadOptions opt;
    opt.threads = 1;
    try {
      o.law = axmp::load_magnetic_law_plugin(plugin_dir() + "/no_such_library.so", json::object(), opt);
    } catch (const axmp::Error& e) {
      o.refused = true;
      o.code = e.code();
      o.what = e.what();
      o.details = json::parse(e.details().empty() ? "{}" : e.details());
    }
    check(o.refused && o.code == "law.plugin_refused" && o.details.value("check", "") == "open" &&
              !o.details.value("message", "").empty(),
          "a missing file: check open with the loader's message");
  }
  expect_refused("an entry of another name", load("knee_no_entry"), "entry", [](const json& d) {
    check(d.value("symbol", "") == AXMP_MAGNETIC_LAW_V1_ENTRY, "entry: details.symbol names the entry");
  });
  expect_refused("a descriptor smaller than the core", load("knee_small"), "descriptor_size", [](const json& d) {
    check(jnum(d, "minimum") == static_cast<double>(AXMP_MAGNETIC_LAW_V1_CORE_SIZE) &&
              jnum(d, "size") < jnum(d, "minimum"),
          "descriptor_size: size and minimum");
  });
  expect_refused("version 2", load("knee_v2"), "abi_version", [](const json& d) {
    check(jnum(d, "found") == 2 && d.contains("supported") && d["supported"] == json::array({1}),
          "abi_version: found 2, supported [1]");
  });
  for (const char* v : {"iso_no_scalar", "scalar_not_iso", "no_evaluation", "unknown_flag", "coenergy_asym"})
    expect_refused(std::string("declarations of ") + v, load(v), "declarations",
                   [](const json& d) { check(!d.value("reason", "").empty(), "declarations: a reason"); });
  expect_refused("a reserved entry set", load("reserved_set"), "reserved");
  expect_refused("create fails", load("knee", {{"fail_create", 1}}), "create", [](const json& d) {
    check(d.value("message", "").find("create failed as asked") != std::string::npos,
          "create: the plug-in's message is passed on");
  });
  expect_refused("an unknown parameter (the plug-in refuses it)", load("knee", {{"no_such", 1}}), "create");
  expect_refused("a data end that is not positive", load("knee", {{"B_max_T", -1.0}}), "range");
  expect_refused("a pinned SHA-256 that differs", load("knee", json::object(), 1, std::string(64, '0')), "sha256",
                 [](const json& d) {
                   check(d.value("expected", "") == std::string(64, '0') && d.value("found", "").size() == 64,
                         "sha256: expected and found");
                 });
  check(!loaded(lib("knee_v2")) && !loaded(lib("knee_small")) && !loaded(lib("reserved_set")),
        "a refused library is not left loaded");
  // numbers on the sample
  expect_refused("NaN on a band of the sample", load("knee", {{"nan_from_T", 2.9}, {"nan_to_T", 3.1}}), "finite",
                 [](const json& d) {
                   const double b = jnum(d, "B_norm_T");
                   check(b >= 2.9 && b <= 3.1 && jnum(d, "row") >= 0, "finite: the row, its |B| " + num(b));
                 });
  expect_refused("a failure status on a band of the sample",
                 load("knee", {{"status_from_T", 2.9}, {"status_to_T", 3.1}}), "finite", [](const json& d) {
                   check(jnum(d, "B_norm_T") >= 2.9 && jnum(d, "status") == 1, "finite: the status and the row");
                 });
  expect_refused("NaN through the vector entry", load("knee_vector", {{"nan_from_T", 2.9}, {"nan_to_T", 3.1}}),
                 "finite");
  expect_refused("H(0) != 0", load("knee", {{"H0_A_m", 1.0}}), "zero",
                 [](const json& d) { check(jnum(d, "H_A_m") == 1.0, "zero: H at 0"); });
  for (double s : {1.001, 1.0001}) {
    expect_refused("a tangent scaled by " + num(s), load("knee", {{"jacobian_scale", s}}), "tangent",
                   [s](const json& d) {
                     const double m = jnum(d, "measured");
                     check(m >= 0.5 * (s - 1) && m <= 2 * (s - 1) && jnum(d, "tolerance") == 1e-6,
                           "tangent: measured " + num(m) + " for a defect " + num(s - 1));
                   });
  }
  expect_refused("a tangent scaled by 1 - 1e-5 (ten times the tolerance)", load("knee", {{"jacobian_scale", 1.0 - 1e-5}}),
                 "tangent", [](const json& d) {
                   const double m = jnum(d, "measured");
                   check(m >= 0.5e-5 && m <= 2e-5, "tangent: measured " + num(m) + " for a defect 1e-5");
                 });
  check(!load("knee", {{"jacobian_scale", 1.0 - 1e-8}}).refused,
        "a tangent wrong by 1e-8 is below the tolerance (1e-6) and loads (scaled down: up, the saturated slope would "
        "exceed 1/mu0)");
  expect_refused("a vector tangent scaled", load("tensor", {{"jacobian_scale", 1.001}}), "tangent");
  for (double s : {1.001, 1.0001})
    expect_refused("an energy scaled by " + num(s), load("knee", {{"energy_scale", s}}), "energy", [s](const json& d) {
      const double m = jnum(d, "measured");
      check(m >= 0.5 * (s - 1) && m <= 2 * (s - 1), "energy: measured " + num(m));
    });
  check(!load("knee", {{"energy_scale", 1.0 + 1e-8}}).refused, "an energy wrong by 1e-8 loads");
  expect_refused("a non-symmetric tangent declared symmetric", load("tensor_asym_claims_sym"), "symmetry",
                 [](const json& d) {
                   check(jnum(d, "measured") > 0.1 && jnum(d, "tolerance") == 1e-12, "symmetry: measured defect");
                 });
  expect_refused("dH/dB above 1/mu0 beyond 3 T", load("knee", {{"slope_above_T", 3.0}, {"slope_factor", 1.5}}),
                 "admissibility", [](const json& d) {
                   check(jnum(d, "B_norm_T") > 3.0 && std::fabs(jnum(d, "dHdB") / nu_vac - 1.5) < 1e-12 &&
                             jnum(d, "limit") == nu_vac && jnum(d, "count") >= 1,
                         "admissibility: the row beyond 3 T, dH/dB 1.5/mu0 against the limit 1/mu0");
                 });
  expect_refused("dH/dB negative beyond 3 T", load("knee", {{"slope_above_T", 3.0}, {"slope_factor", -0.5}}),
                 "admissibility", [](const json& d) { check(jnum(d, "dHdB") < 0, "admissibility: dH/dB < 0"); });
  check(!load("knee", {{"slope_above_T", 3.0}, {"slope_factor", 1.0}}).refused,
        "the slope 1/mu0 itself is admissible (the knee's own continuation)");
  expect_refused("a tensor with an eigenvalue above 1/mu0", load("tensor", {{"s33", 1.5}}), "admissibility",
                 [](const json& d) {
                   check(d.contains("eigenvalues") && jnum(d, "limit") == nu_vac, "admissibility: the eigenvalues");
                 });
  expect_refused("a tensor that is not positive definite", load("tensor", {{"s11", -1e-3}}), "admissibility");
  expect_refused("two entries that disagree", load("knee", {{"vector_scale", 1.001}}), "isotropic_consistency",
                 [](const json& d) {
                   const double m = jnum(d, "measured");
                   check(m >= 5e-4 && m <= 2e-3 && jnum(d, "tolerance") == 1e-12, "isotropic_consistency: measured " + num(m));
                 });
  check(!load("knee_scalar_only", {{"vector_scale", 1.001}}).refused,
        "without a vector entry there is nothing to agree with (the scalar law defines the vector law)");
}

// ----------------------------------------------------------------------------------------------- 5. threads
void threads() {
  expect_refused("no thread-safety declaration, 4 threads", load("knee_unsafe", json::object(), 4), "thread_safety",
                 [](const json& d) {
                   check(d.value("declared", true) == false && jnum(d, "threads") == 4,
                         "thread_safety: not declared, 4 threads");
                 });
  {
    Outcome o = load("knee_unsafe", json::object(), 1);
    check(!o.refused && o.law && !o.law->thread_safe(), "no declaration, one thread: loads, thread_safe() false");
  }
  expect_refused("declared thread safe but not, 4 threads", load("knee", {{"racy", 1}}, 4), "thread_safety",
                 [](const json& d) {
                   check(d.value("declared", false) == true && jnum(d, "row") >= 0,
                         "thread_safety: declared, the concurrent pass differs at a row");
                 });
  check(!load("knee", {{"racy", 1}}, 1).refused, "the same law on one thread: no concurrent pass, loads");
  Outcome o = load("knee", {{"mu_r", 800.0}, {"B_sat_T", 1.7}}, 4);
  check(!o.refused, "a thread-safe law, 4 threads: loads (the concurrent pass agrees): " + o.what);
  if (o.refused) return;
  if (!o.refused) {
    const json ts = o.law->report().details["checks"].value("thread_safety", json::object());
    check(ts.value("concurrent", "") == "passed" && jnum(ts, "threads") >= 2, "report: the concurrent pass ran");
  }
  // several threads at once give the serial bits
  const std::vector<double> Bs = magnitudes(1.7, 7);
  std::vector<MagneticLawPoint> serial(Bs.size());
  for (size_t k = 0; k < Bs.size(); ++k) {
    const double B[3] = {Bs[k] * 0.6, -Bs[k] * 0.8, 0.0};
    o.law->eval(B, Bs[k], LawContext{}, LawWant::all, serial[k]);
  }
  std::atomic<int> bad{0};
  std::vector<std::thread> th;
  for (int t = 0; t < 4; ++t)
    th.emplace_back([&] {
      for (int rep = 0; rep < 20; ++rep)
        for (size_t k = 0; k < Bs.size(); ++k) {
          const double B[3] = {Bs[k] * 0.6, -Bs[k] * 0.8, 0.0};
          MagneticLawPoint p{};
          o.law->eval(B, Bs[k], LawContext{}, LawWant::all, p);
          if (std::memcmp(p.H, serial[k].H, sizeof p.H) || std::memcmp(p.dHdB, serial[k].dHdB, sizeof p.dHdB) ||
              bits(p.w) != bits(serial[k].w))
            ++bad;
        }
    });
  for (auto& t : th) t.join();
  check(bad == 0, "four threads at once: the serial bits (" + std::to_string(bad.load()) + " differ)");
}

// ---------------------------------------------------------------------------------------------- 6. lifetime
void lifetime() {
  const std::string p = lib("knee_scalar_only");
  check(!loaded(p), "lifetime: not loaded before");
  {
    Outcome a = load("knee_scalar_only", {{"mu_r", 1000.0}, {"B_sat_T", 1.5}});
    Outcome b = load("knee_scalar_only", {{"mu_r", 200.0}, {"B_sat_T", 1.0}});
    check(!a.refused && !b.refused, "lifetime: two laws of one library");
    if (a.refused || b.refused) return;
    check(a.law->isotropic() && b.law->isotropic() && a.law->isotropic()->H(1.2) == KneeBH(1000.0, 1.5).H(1.2) &&
              b.law->isotropic()->H(1.2) == KneeBH(200.0, 1.0).H(1.2),
          "lifetime: two instances with their own parameters");
    std::vector<long long> s = stats(p);
    check(s.size() == 11 && s[kCreates] == 2 && s[kDestroys] == 0, "lifetime: two creates, no destroy yet");
    a.law.reset();
    s = stats(p);
    check(loaded(p) && s.size() == 11 && s[kDestroys] == 1, "lifetime: one destroyed, the library stays loaded");
  }
  check(!loaded(p), "lifetime: unloaded with the last law made from it");
  {
    Outcome r = load("knee_scalar_only", {{"jacobian_scale", 2.0}});
    check(r.refused && !loaded(p), "lifetime: a law refused after create is destroyed and its library unloaded");
  }
}

// ---------------------------------------------------------------------------- 7. beyond the checked sample
void beyond_the_sample() {
  Outcome o = load("knee", {{"mu_r", 500.0}, {"B_sat_T", 1.2}, {"nan_from_T", 150.0}});
  check(!o.refused && o.law->isotropic(), "NaN only beyond the sample (150 T): loads (the sample ends at 100 T): " + o.what);
  if (!o.refused && o.law->isotropic()) {
    const BHLaw* iso = o.law->isotropic();
    const double B[3] = {0.0, 200.0, 0.0};
    MagneticLawPoint p{};
    o.law->eval(B, 200.0, LawContext{}, LawWant::all, p);
    check(std::isnan(p.H[1]) && std::isnan(p.dHdB[1][1]) && std::isnan(p.w), "NaN at 200 T is NaN to the caller");
    // the solution of H = 1e9 A/m is 1257 T, where the law is NaN: no finite B solves it
    check(std::isnan(iso->B_of_H(1e9)),
          "B_of_H where the law is NaN: NaN, not a finite B whose H is NaN (" + num(iso->B_of_H(1e9)) + ")");
    // the solutions of these lie below 150 T, but the first bracket (H / dH/dB(0), up to 6.3e3 T) reaches the NaN:
    // the present bracketing returns a finite B whose H is NaN; the solution must be found
    const double Hs = 1.2 / (mu0 * 500.0);
    for (double h : {1e6, 1e7, 5e7, 1e8}) {
      const double want = 1.2 + mu0 * (h - Hs);
      const double got = iso->B_of_H(h);
      check(std::fabs(got - want) <= 1e-12 * want && std::isfinite(iso->H(got)),
            "B_of_H(" + num(h) + ") below the NaN: " + num(got) + " against the closed form " + num(want));
    }
    const KneeBH ref(500.0, 1.2);
    for (double h : {1.0, 1e2, 1e3, 1e4})  // brackets that stay below 150 T: the present arithmetic, bit for bit
      check(same_iterated(iso->B_of_H(h), frozen_B_of_H(ref, h)), "B_of_H below the NaN: unchanged at H " + num(h));
  }
  Outcome s = load("knee", {{"status_from_T", 150.0}});
  check(!s.refused && s.law->isotropic(), "a failure status beyond the sample: loads: " + s.what);
  if (!s.refused && s.law->isotropic()) {
    const BHLaw* iso = s.law->isotropic();
    check(std::isnan(iso->H(200.0)) && std::isnan(iso->dHdB(200.0)) && std::isnan(iso->energy(200.0)),
          "a failure status is NaN in the scalar law");
    const double B[3] = {200.0, 0.0, 0.0};
    MagneticLawPoint p{};
    s.law->eval(B, 200.0, LawContext{}, LawWant::all, p);
    check(std::isnan(p.H[0]) && std::isnan(p.dHdB[0][0]) && std::isnan(p.w), "and in the vector law");
  }
  Outcome sv = load("knee_vector", {{"status_from_T", 150.0}});
  if (!sv.refused) {
    const double B[3] = {200.0, 0.0, 0.0};
    MagneticLawPoint p{};
    sv.law->eval(B, 200.0, LawContext{}, LawWant::all, p);
    check(std::isnan(p.H[0]) && std::isnan(p.dHdB[0][0]) && std::isnan(p.w),
          "a failure status of the vector entry is NaN to the caller");
  } else {
    check(false, "knee_vector with a status beyond the sample loads: " + sv.what);
  }
  Outcome f = load("knee", {{"mu_r", 500.0}, {"B_sat_T", 1.2}, {"flat_above_T", 150.0}});
  check(!f.refused && f.law->isotropic(), "constant beyond the sample: loads: " + f.what);
  if (!f.refused && f.law->isotropic()) {
    // H stays below 1e10 A/m for every B: the bracketing must stop (it doubled B forever) and say NaN
    check(std::isnan(f.law->isotropic()->B_of_H(1e10)), "B_of_H of an H the law never reaches: NaN, in bounded time");
  }
}

}  // namespace

int main() {
  report_of_a_loaded_law();
  knee_bit_for_bit("knee", 1000.0, 2.0, 11);
  knee_bit_for_bit("knee", 500.0, 1.2, 12);
  knee_bit_for_bit("knee", 1000.0, 1.5, 13);
  knee_bit_for_bit("knee_scalar_only", 1000.0, 1.5, 14);
  knee_bit_for_bit("knee_vector", 1000.0, 1.5, 15);
  refusals();
  threads();
  lifetime();
  beyond_the_sample();
  std::printf("%lld checks, %d failures (bitwise comparisons: %s)\n", checks, failures, kBitwise ? "yes" : "4 ulp");
  return failures == 0 ? 0 : 1;
}
