// The shared time-stepping header of the transient analyses (cpp/src/transient_control.hpp), without any engine:
// BDF coefficients for variable steps, the local-error estimator from the predictor, the step-size controller (ratio
// cap 2, two backward-Euler steps after a start or a break, steps that end on breaks and saved times, rejections and
// stops), waveforms, the energy ledger, the series table with its decimation, and the stored-zip .npz writer.
//
// Every check has a reference that does not come from the header:
//   - closed forms: alpha = (1 + 2 rho)/(1 + rho), beta = rho^2/(1 + rho); the BDF2 rate is exact for quadratics and
//     its error for a cubic is -x''' dt (dt + dt_prev)/6; theta = 1/3 and 2/11 for equal steps, and the BDF2 theta in
//     the reduced form dt (dt + dt1) / ((dt1 + 2 dt)(dt + dt1 + dt2) + dt (dt + dt1)) derived from E_c/(E_c + E_p);
//   - the estimator against the true local error of y' = -y with exact history (the ratio tends to 1 at first order);
//   - y' = -lambda y on variable steps: global errors of order 1 and 2;
//   - the controller: every attempt of random scripts checked against the rules written out below (step end, start
//     rule, coefficients, factor and clip, ratio cap, stop reasons), plus hand-computed sequences;
//   - the ratio cap: the modified-energy inequality E~_{n+1} - E~_n + (1 - c) dt |v|^2 <= 0, c = 2/3, of every BDF2
//     step of y' = -lambda y on the controller's steps;
//   - the ledger: hand sums of scripted steps; R-C and R-L circuits with smooth drives against the exact energies
//     (quadrature of the closed-form current), the discrete identities to round-off, orders 1 and 2;
//   - waveforms: hand values and integrals, 3-point Gauss pinned by its error on t^6, splitting at declared breaks;
//   - the .npz files: a zip and .npy reader written here, with its own bitwise CRC-32.
//
// With --write-npz DIR the program writes the files that tests/test_transient_control_npz.py reads back with NumPy,
// and exits.
#include "../src/transient_control.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#if defined(__unix__)
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace tc = axmp::transient;
namespace fs = std::filesystem;

static int failures = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAILED: %s\n", what.c_str());
  }
}
static bool rel_close(double a, double b, double tol) {
  if (!std::isfinite(a) || !std::isfinite(b)) return a == b;
  return std::fabs(a - b) <= tol * std::max(std::fabs(a), std::fabs(b));
}
static std::string str(double x) {
  char b[64];
  std::snprintf(b, sizeof b, "%.17g", x);
  return b;
}
template <class E, class F>
static bool throws(F f) {
  try {
    f();
  } catch (const E&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}
static const double kNaN = std::numeric_limits<double>::quiet_NaN();
static const double kInf = std::numeric_limits<double>::infinity();

// ------------------------------------------------------------------ 1. BDF coefficients
static void test_bdf() {
  const tc::Bdf e = tc::Bdf::euler();
  check(e.alpha == 1.0 && e.beta == 0.0, "Bdf::euler() is alpha 1, beta 0");
  struct Case {
    double rho, alpha, beta;
  };
  // rho = 1: 3/2, 1/2; rho = 2: 5/3, 4/3; rho = 1/2: 4/3, 1/6; rho = 1/4: 6/5, 1/20
  for (const Case& c : {Case{1.0, 1.5, 0.5}, Case{2.0, 5.0 / 3.0, 4.0 / 3.0}, Case{0.5, 4.0 / 3.0, 1.0 / 6.0},
                        Case{0.25, 1.2, 0.05}}) {
    const tc::Bdf b = tc::Bdf::bdf2(c.rho);
    check(rel_close(b.alpha, c.alpha, 1e-15) && rel_close(b.beta, c.beta, 1e-15),
          "Bdf::bdf2(" + str(c.rho) + ") = (" + str(b.alpha) + ", " + str(b.beta) + "), expected (" + str(c.alpha) +
              ", " + str(c.beta) + ")");
  }
  // The rate (alpha (x_{n+1} - x_n) - beta (x_n - x_{n-1}))/dt is exact for quadratics at every ratio, and for x = t^3
  // its error is -x''' dt (dt + dt_prev)/6 = -dt (dt + dt_prev).
  for (double rho : {0.1, 0.37, 1.0, 1.9, 2.0, 3.3}) {
    const double hp = 0.3, h = rho * hp, t0 = 0.7, t1 = t0 + hp, t2 = t1 + h;
    const tc::Bdf b = tc::Bdf::bdf2(rho);
    auto q = [](double t) { return 1.3 - 0.4 * t + 2.1 * t * t; };
    const double dq = (b.alpha * (q(t2) - q(t1)) - b.beta * (q(t1) - q(t0))) / h;
    check(rel_close(dq, -0.4 + 4.2 * t2, 1e-13), "BDF2 rate exact for a quadratic at rho " + str(rho));
    auto c = [](double t) { return t * t * t; };
    const double dc = (b.alpha * (c(t2) - c(t1)) - b.beta * (c(t1) - c(t0))) / h;
    check(rel_close(dc - 3 * t2 * t2, -h * (h + hp), 1e-10),
          "BDF2 rate error for t^3 is -dt (dt + dt_prev) at rho " + str(rho) + ": " + str(dc - 3 * t2 * t2));
  }
  for (double bad : {0.0, -1.0, kNaN, kInf})
    check(throws<std::invalid_argument>([&] { tc::Bdf::bdf2(bad); }), "Bdf::bdf2(" + str(bad) + ") throws");
}

// ------------------------------------------------------------------ 2. estimator constants and predictor weights
static double theta2_reduced(double h, double h1, double h2) {
  return h * (h + h1) / ((h1 + 2 * h) * (h + h1 + h2) + h * (h + h1));
}
static std::array<double, 3> lagrange_weights(int degree, double h, double h1, double h2) {
  // nodes 0 (x_n), -h1 (x_{n-1}), -h1 - h2 (x_{n-2}); evaluation at +h
  if (degree == 0) return {1, 0, 0};
  if (degree == 1) return {(h + h1) / h1, -h / h1, 0};
  const double a = 0, b = -h1, c = -h1 - h2, x = h;
  return {(x - b) * (x - c) / ((a - b) * (a - c)), (x - a) * (x - c) / ((b - a) * (b - c)),
          (x - a) * (x - b) / ((c - a) * (c - b))};
}
static void test_estimator() {
  for (double h : {1e-3, 0.25, 7.0}) {
    check(rel_close(tc::estimator_theta(1, h, h, h), 1.0 / 3.0, 1e-15), "theta = 1/3 for equal Euler steps");
    check(rel_close(tc::estimator_theta(2, h, h, h), 2.0 / 11.0, 1e-14), "theta = 2/11 for equal BDF2 steps");
  }
  struct S {
    double h, h1, h2;
  };
  for (const S& s : {S{1, 0.5, 0.5}, S{1, 2, 1}, S{1.2, 0.7, 2}, S{0.3, 0.6, 0.15}, S{2, 1, 3}}) {
    check(rel_close(tc::estimator_theta(1, s.h, s.h1, s.h2), s.h / (2 * s.h + s.h1), 1e-15),
          "Euler theta = dt/(2 dt + dt_prev) at " + str(s.h) + "," + str(s.h1));
    check(rel_close(tc::estimator_theta(2, s.h, s.h1, s.h2), theta2_reduced(s.h, s.h1, s.h2), 1e-13),
          "BDF2 theta = E_c/(E_c + E_p) at " + str(s.h) + "," + str(s.h1) + "," + str(s.h2));
  }
  check(throws<std::invalid_argument>([] { tc::estimator_theta(3, 1, 1, 1); }), "estimator_theta(order 3) throws");
  check(throws<std::invalid_argument>([] { tc::estimator_theta(1, 1, 0, 0); }), "estimator_theta(1, dt_prev 0) throws");
  check(throws<std::invalid_argument>([] { tc::estimator_theta(2, 1, 1, 0); }), "estimator_theta(2, dt_prev2 0) throws");

  // Against the true local error of y' = -y (exact history at t_n = 1 and before): the estimate theta (y_{n+1} -
  // y_pred) over the true error y_{n+1} - exp(-t_{n+1}) tends to 1 at first order in the step. A wrong constant
  // (for example E_c/E_p, 11/9 too large at equal steps) keeps the ratio away from 1 at every step size.
  auto y = [](double t) { return std::exp(-t); };
  for (const S& s : {S{1, 1, 1}, S{1, 0.5, 0.5}, S{1, 2, 1}, S{1.2, 0.7, 2}}) {
    double dev1[2], dev2[2];
    for (int i = 0; i < 2; ++i) {
      const double base = i == 0 ? 2e-3 : 1e-3;
      const double h = s.h * base, h1 = s.h1 * base, h2 = s.h2 * base, tn = 1.0, t1 = tn + h;
      const double yn = y(tn), ym = y(tn - h1), ymm = y(tn - h1 - h2);
      // backward Euler step and the linear predictor
      const double ye = yn / (1 + h);
      const std::array<double, 3> w1 = lagrange_weights(1, h, h1, h2);
      const double est1 = tc::estimator_theta(1, h, h1, h2) * (ye - (w1[0] * yn + w1[1] * ym));
      dev1[i] = std::fabs(est1 / (ye - y(t1)) - 1);
      // BDF2 step (coefficients from the closed form) and the quadratic predictor
      const double rho = h / h1, al = (1 + 2 * rho) / (1 + rho), be = rho * rho / (1 + rho);
      const double y2 = (al * yn + be * (yn - ym)) / (al + h);
      const std::array<double, 3> w2 = lagrange_weights(2, h, h1, h2);
      const double est2 = tc::estimator_theta(2, h, h1, h2) * (y2 - (w2[0] * yn + w2[1] * ym + w2[2] * ymm));
      dev2[i] = std::fabs(est2 / (y2 - y(t1)) - 1);
    }
    const std::string at = " at ratios " + str(s.h) + ":" + str(s.h1) + ":" + str(s.h2);
    check(dev1[0] < 1e-2 && dev1[1] / dev1[0] > 0.4 && dev1[1] / dev1[0] < 0.6,
          "Euler estimate / true local error -> 1 at first order" + at + ": " + str(dev1[0]) + ", " + str(dev1[1]));
    check(dev2[0] < 1e-2 && dev2[1] / dev2[0] > 0.4 && dev2[1] / dev2[0] < 0.6,
          "BDF2 estimate / true local error -> 1 at first order" + at + ": " + str(dev2[0]) + ", " + str(dev2[1]));
  }

  // predictor weights: the polynomial through the last values (degree 0, 1, 2), exact for polynomials of that degree
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> U(0.1, 3.0);
  for (int k = 0; k < 50; ++k) {
    const double h = U(rng), h1 = U(rng), h2 = U(rng);
    for (int d = 0; d <= 2; ++d) {
      const std::array<double, 3> w = tc::predictor_weights(d, h, h1, d == 2 ? h2 : (d == 1 ? 0.0 : 0.0));
      const std::array<double, 3> r = lagrange_weights(d, h, h1, h2);
      bool ok = true;
      for (int i = 0; i < 3; ++i) ok = ok && std::fabs(w[i] - r[i]) <= 1e-12 * (1 + std::fabs(r[i]));
      check(ok, "predictor_weights(" + std::to_string(d) + ") equal the Lagrange weights");
      auto p = [&](double t) { return 0.7 - 1.1 * t + (d == 2 ? 0.45 * t * t : 0.0); };
      if (d >= 1) {
        const double pred = w[0] * p(0) + w[1] * p(-h1) + w[2] * p(-h1 - h2);
        check(std::fabs(pred - p(h)) <= 1e-11 * (1 + std::fabs(p(h))), "predictor exact for a polynomial of its degree");
      }
    }
  }
  check(throws<std::invalid_argument>([] { tc::predictor_weights(3, 1, 1, 1); }), "predictor_weights(3) throws");
}

// ------------------------------------------------------------------ 3. waveforms
static void test_waveforms() {
  const std::vector<double> T{0.5, 1.0, 2.0}, V{1.0, 3.0, -1.0};
  const tc::Waveform w = tc::Waveform::table(T, V);
  struct P {
    double t, v;
  };
  for (const P& p : {P{-3, 1}, P{0, 1}, P{0.5, 1}, P{0.75, 2}, P{1.0, 3}, P{1.5, 1}, P{2.0, -1}, P{5, -1}})
    check(rel_close(w.value(p.t), p.v, 1e-15) || w.value(p.t) == p.v, "table value at " + str(p.t));
  check(w.value(1.0) == 3.0 && w.value(2.0) == -1.0 && w.value(0.5) == 1.0, "table values at the nodes are exact");
  check(w.breaks() == T, "table breaks are its nodes");
  check(std::isnan(w.value(kNaN)) && std::isnan(w.integral(0.0, kNaN)) && std::isnan(w.integral(kNaN, 1.0)),
        "table value and integral at a NaN time are NaN (no read past the table)");
  check(w.value(kInf) == -1.0 && w.value(-kInf) == 1.0, "table value at +-inf is the end value");
  check(w.period_s() == 0.0 && w.is_table(), "table: no period");
  // integrals: [0, 3] = 0.5 + 1 + 1 - 1 = 1.5; [0.75, 1.5] = 0.625 + 1 = 1.625
  check(rel_close(w.integral(0, 3), 1.5, 1e-15), "table integral over [0, 3] (constant extension both sides)");
  check(rel_close(w.integral(0.75, 1.5), 1.625, 1e-15), "table integral over [0.75, 1.5]");
  check(rel_close(w.integral(1.5, 0.75), -1.625, 1e-15), "table integral with reversed limits");
  check(w.integral(1.2, 1.2) == 0.0, "table integral over an empty interval");
  check(rel_close(w.integral(2.5, 4.0), -1.5, 1e-15) && rel_close(w.integral(-1.0, 0.25), 1.25, 1e-15),
        "table integral outside the nodes");
  std::mt19937_64 rng(11);
  std::uniform_real_distribution<double> U(-1.0, 3.0);
  for (int k = 0; k < 100; ++k) {
    const double a = U(rng), b = U(rng), c = U(rng);
    check(std::fabs(w.integral(a, b) + w.integral(b, c) - w.integral(a, c)) <= 1e-14, "table integral is additive");
  }
  const tc::Waveform wb = tc::Waveform::table_with_breaks(T, V, {7.0, 1.0, -2.0, 1.0}, 0.25);
  check(wb.breaks() == std::vector<double>({-2.0, 1.0, 7.0}), "table_with_breaks: declared breaks only, sorted, unique");
  check(wb.period_s() == 0.25 && wb.value(0.75) == w.value(0.75) && wb.integral(0, 3) == w.integral(0, 3),
        "table_with_breaks: same function, period kept");
  check(tc::Waveform::table(T, V, 0.4).period_s() == 0.4, "table period");
  const tc::Waveform one = tc::Waveform::table({2.0}, {4.0});
  check(one.value(-1) == 4.0 && one.value(9) == 4.0 && rel_close(one.integral(1, 3.5), 10.0, 1e-15),
        "single-node table is constant");
  check(throws<std::invalid_argument>([] { tc::Waveform::table({}, {}); }), "empty table throws");
  check(throws<std::invalid_argument>([] { tc::Waveform::table({0, 1}, {1}); }), "table size mismatch throws");
  check(throws<std::invalid_argument>([] { tc::Waveform::table({0, 1, 1}, {1, 2, 3}); }), "repeated table time throws");
  check(throws<std::invalid_argument>([] { tc::Waveform::table({0, 2, 1}, {1, 2, 3}); }), "decreasing table time throws");
  check(throws<std::invalid_argument>([] { tc::Waveform::table({0, kNaN}, {1, 2}); }), "NaN table time throws");
  check(throws<std::invalid_argument>([] { tc::Waveform::table({0, 1}, {1, kInf}); }), "infinite table value throws");
  check(throws<std::invalid_argument>([] { tc::Waveform::table({0, 1}, {1, 2}, -1.0); }), "negative period throws");

  const tc::Waveform c = tc::Waveform::constant(2.5);
  check(c.value(-4) == 2.5 && c.value(1e9) == 2.5 && rel_close(c.integral(-1, 3), 10.0, 1e-15) && c.breaks().empty() &&
            c.period_s() == 0.0 && !c.is_table(),
        "constant waveform");
  const tc::Waveform z;
  check(z.value(3.0) == 0.0 && z.integral(0, 1) == 0.0 && z.breaks().empty(), "default waveform is the constant 0");

  // expressions: 3-point Gauss-Legendre on each piece between declared breaks
  auto p5 = [](double t) { return t * t * t * t * t - 2 * t * t * t + 1; };
  const tc::Waveform e5 = tc::Waveform::expression(p5);
  auto P5 = [](double t) { return std::pow(t, 6) / 6 - std::pow(t, 4) / 2 + t; };
  check(rel_close(e5.integral(0.3, 1.7), P5(1.7) - P5(0.3), 1e-14), "expression integral exact for degree 5");
  check(e5.value(1.3) == p5(1.3) && e5.breaks().empty() && !e5.is_table(), "expression value is the function");
  const tc::Waveform e6 = tc::Waveform::expression([](double t) { return std::pow(t, 6); });
  check(rel_close(e6.integral(0, 1), 1.0 / 7.0 - 1.0 / 2800.0, 1e-14),
        "expression integral of t^6 on [0, 1] is 1/7 - 1/2800 (the 3-point Gauss rule): " + str(e6.integral(0, 1)));
  auto kink = [](double t) { return std::pow(std::fabs(t - 1.0), 5); };
  const tc::Waveform ek = tc::Waveform::expression(kink, {3.0, 1.0, -1.0, 1.0}, 0.5);
  check(ek.breaks() == std::vector<double>({-1.0, 1.0, 3.0}) && ek.period_s() == 0.5, "expression breaks and period");
  check(rel_close(ek.integral(0, 2), 1.0 / 3.0, 1e-14), "expression integral split at a declared break");
  check(rel_close(ek.integral(0.5, 2), (std::pow(0.5, 6) + 1) / 6, 1e-14), "expression integral split, unequal pieces");
  check(rel_close(ek.integral(2, 0), -1.0 / 3.0, 1e-14), "expression integral with reversed limits");
  const tc::Waveform enob = tc::Waveform::expression(kink);
  check(std::fabs(enob.integral(0, 2) - 1.0 / 3.0) > 1e-2, "control: without the break the rule is not exact");
  check(throws<std::invalid_argument>([] { tc::Waveform::expression(std::function<double(double)>()); }),
        "empty expression throws");
  check(throws<std::invalid_argument>([] { tc::Waveform::expression([](double) { return 0.0; }, {kNaN}); }),
        "NaN break throws");
}

// ------------------------------------------------------------------ 4. controller: per-attempt rules on scripts
enum class Ev { accept, reject, newton, newton_fatal };
struct Step {
  tc::Attempt a;
  Ev ev;
  double err;
};
// The rules, written out independently of the header:
//   limits: g = the smallest gap between consecutive points of {0, breaks in (0, t_end), saved times in (0, t_end],
//     t_end}; min_step = max(64 eps t_end, m), m = min(given min_step_s, 1e-3 g), or min(1e-10 t_end, 1e-6 g) by
//     default (a given value below 64 eps t_end is refused); max_step = the
//     given one or t_end/20 (period/40 if smaller); first step = the given one (it must lie in [min, max]) or
//     min(max, max(min, 1e-3 s1)), s1 = the first break or t_end;
//   step end: list mode (steps_s, or steps = N with the grid (k t_end)/N) -> the next listed time after t; otherwise
//     p = the next stop point after t, d = p - t, h the proposal: d <= h (1 + 1e-9) -> p exactly; else d < 2 h ->
//     t + d/2; else t + h (adaptive) or anchor + (j + 1) h (step_s: anchor = the last stop point reached, j = steps
//     since it);
//   start rule: k = accepted steps since the start or the last accepted step that ended on a break; in a fixed-step
//     mode a step longer than 2 dt_prev (1 + 1e-9) + 2 eps |t_new| (with k >= 1) is taken with k = 0 (a restart);
//     k = 0: Euler, reference half_steps, theta 2, predictor (1, 0, 0), exponent 2; k >= 1 with run order 1 or
//     k = 1: Euler, linear predictor, theta dt/(2 dt + dt1), exponent 2; else BDF2(dt/dt1), quadratic predictor,
//     theta2, exponent 3; after acceptance k = (k of the attempt) + 1, or 0 when it ended on a break;
//   accepted: h = min(2 dt, max(min_step, min(max_step, dt clip(0.9 (rtol/err)^(1/q), 0.5, 2)))), err = 0 -> factor 2;
//   rejected: consecutive >= limit -> rejection_limit; else h = dt clip(0.9 (rtol/err)^(1/q), 0.25, 0.9) (0.25 for a
//     non-finite err), h < min_step -> step_underflow;
//   Newton failure: retry -> as a rejection with h = dt/2; fatal or in a fixed-step mode -> newton_failed;
//   bounds: every BDF2 step has dt <= 2 dt_prev (1 + 1e-9) + 2 eps t_new and every adaptive step dt <= max_step
//     (1 + 1e-9) + 2 eps t_new (the 1e-9 is the snap onto a stop point, the eps term the rounding of t + h);
//   proposed_step(): h (adaptive, step_s), the next listed time minus t (list modes), 0 once the run is done.
struct Checker {
  tc::ControllerOptions o;  // as given (zeros replaced by the limits above)
  std::vector<double> stops;
  std::vector<double> breaks, saves, list;
  bool adaptive = true, anchored = false;
  double t = 0, h = 0, dt1 = 0, dt2 = 0, anchor = 0;
  long long j = 0;
  int k = 0, k_attempt = 0, accepted = 0, rejected = 0, newton = 0, consecutive = 0;
  tc::StopReason expect_stop = tc::StopReason::none;
  std::string tag;

  Checker(const tc::ControllerOptions& opt, const std::string& tag_) : o(opt), tag(tag_) {
    const double eps = std::numeric_limits<double>::epsilon();
    for (double b : o.breaks_s)
      if (b > 0 && b < o.t_end_s) breaks.push_back(b);
    for (double s : o.save_times_s)
      if (s > 0 && s <= o.t_end_s) saves.push_back(s);
    auto su = [](std::vector<double>& v) {
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end()), v.end());
    };
    su(breaks);
    su(saves);
    stops = breaks;
    stops.insert(stops.end(), saves.begin(), saves.end());
    stops.push_back(o.t_end_s);
    su(stops);
    double g = stops[0];
    for (std::size_t i = 1; i < stops.size(); ++i) g = std::min(g, stops[i] - stops[i - 1]);
    const double seg = breaks.empty() ? o.t_end_s : breaks[0];
    double mx = o.t_end_s / 20;
    if (o.period_s > 0) mx = std::min(mx, o.period_s / 40);
    const double m = o.min_step_s > 0 ? std::min(o.min_step_s, 1e-3 * g) : std::min(1e-10 * o.t_end_s, 1e-6 * g);
    o.min_step_s = std::max(64 * eps * o.t_end_s, m);
    if (o.max_step_s == 0) o.max_step_s = mx;
    if (o.first_step_s == 0) o.first_step_s = std::min(o.max_step_s, std::max(o.min_step_s, 1e-3 * seg));
    if (!o.steps_s.empty() || o.steps > 0) {
      adaptive = false;
      if (!o.steps_s.empty()) list = o.steps_s;
      else for (int i = 1; i < o.steps; ++i) list.push_back(i * o.t_end_s / o.steps);
      list.insert(list.end(), stops.begin(), stops.end());
      su(list);
    } else if (o.step_s > 0) {
      adaptive = false, anchored = true, h = o.step_s;
    } else {
      h = o.first_step_s;
    }
  }
  void fail(const std::string& what) { check(false, tag + ": " + what); }
  double expected_proposal() const {
    if (adaptive || anchored) return h;
    return *std::upper_bound(list.begin(), list.end(), t) - t;
  }
  void attempt(const tc::Attempt& a) {
    const double eps = std::numeric_limits<double>::epsilon();
    if (a.t != t) fail("attempt starts at " + str(a.t) + ", expected " + str(t));
    if (a.dt != a.t_new - a.t) fail("dt is not t_new - t");
    if (adaptive || anchored) {
      const double p = *std::upper_bound(stops.begin(), stops.end(), t);
      const double d = p - t;
      if (d <= h * (1 + 1e-9)) {
        if (a.t_new != p) fail("step does not end exactly on the stop point " + str(p) + " (t_new " + str(a.t_new) + ")");
      } else if (d < 2 * h) {
        if (std::fabs(a.t_new - (t + 0.5 * d)) > 1e-14 * std::max(a.t_new, d))
          fail("remaining distance below two steps is not split evenly: t_new " + str(a.t_new));
      } else if (anchored) {
        if (a.t_new != anchor + double(j + 1) * h)
          fail("step_s grid: t_new " + str(a.t_new) + " is not anchor + (j + 1) h = " + str(anchor + double(j + 1) * h));
      } else if (std::fabs(a.t_new - (t + h)) > 1e-14 * std::max(a.t_new, h)) {
        fail("step " + str(a.dt) + " is not the proposal " + str(h) + " at t " + str(t));
      }
    } else {
      const double p = *std::upper_bound(list.begin(), list.end(), t);
      if (a.t_new != p) fail("list step does not end on the next listed time " + str(p));
    }
    const bool on_break = std::binary_search(breaks.begin(), breaks.end(), a.t_new);
    const bool on_save = std::binary_search(saves.begin(), saves.end(), a.t_new);
    if (a.ends_on_break != on_break || a.ends_on_save != on_save || a.ends_on_end != (a.t_new == o.t_end_s))
      fail("flags of the step ending at " + str(a.t_new));
    k_attempt = k;
    if (!adaptive && k >= 1 && a.dt > 2 * dt1 * (1 + 1e-9) + 2 * eps * std::fabs(a.t_new)) k_attempt = 0;
    const int kk = k_attempt;
    if (a.since_restart != kk)
      fail("since_restart " + std::to_string(a.since_restart) + ", expected " + std::to_string(kk) + " at t " + str(t));
    const int order = (o.order == 2 && kk >= 2) ? 2 : 1;
    if (a.order != order) fail("order " + std::to_string(a.order) + " at k " + std::to_string(kk) + " at t " + str(t));
    if (kk == 0) {
      if (a.reference != tc::Reference::half_steps || a.theta != 2.0 || a.exponent != 2 || a.bdf.alpha != 1.0 ||
          a.bdf.beta != 0.0 || a.predictor != std::array<double, 3>{1.0, 0.0, 0.0} || a.dt_prev != 0.0 || a.dt_prev2 != 0.0)
        fail("first step after a start, break or ratio restart: Euler, half steps, theta 2, exponent 2, predictor x_n");
    } else if (order == 1) {
      const std::array<double, 3> w = lagrange_weights(1, a.dt, dt1, 0);
      if (a.reference != tc::Reference::predictor || !rel_close(a.theta, a.dt / (2 * a.dt + dt1), 1e-14) ||
          a.exponent != 2 || a.bdf.alpha != 1.0 || a.bdf.beta != 0.0 || a.dt_prev != dt1 ||
          !rel_close(a.predictor[0], w[0], 1e-13) || !rel_close(a.predictor[1], w[1], 1e-13) || a.predictor[2] != 0.0)
        fail("Euler step with the linear predictor");
    } else {
      const double rho = a.dt / dt1;
      const std::array<double, 3> w = lagrange_weights(2, a.dt, dt1, dt2);
      bool ok = a.reference == tc::Reference::predictor && rel_close(a.theta, theta2_reduced(a.dt, dt1, dt2), 1e-13) &&
                a.exponent == 3 && rel_close(a.bdf.alpha, (1 + 2 * rho) / (1 + rho), 1e-14) &&
                rel_close(a.bdf.beta, rho * rho / (1 + rho), 1e-14) && a.dt_prev == dt1 && a.dt_prev2 == dt2;
      for (int i = 0; i < 3; ++i) ok = ok && std::fabs(a.predictor[i] - w[i]) <= 1e-12 * (1 + std::fabs(w[i]));
      if (!ok) fail("BDF2 step: coefficients, theta, predictor at t " + str(t));
      // the cap: exact for the proposal; the snap onto a stop point may add 1e-9, the rounding of t + h 2 eps t_new
      if (!(a.dt <= 2 * dt1 * (1 + 1e-9) + 2 * eps * a.t_new))
        fail("ratio cap: BDF2 step ratio " + str(rho) + " above 2 at t " + str(t));
    }
    if (adaptive && !(a.dt <= o.max_step_s * (1 + 1e-9) + 2 * eps * a.t_new)) fail("step above max_step_s");
  }
  static double clip(double x, double lo, double hi) { return std::min(hi, std::max(lo, x)); }
  void after(const tc::Attempt& a, Ev ev, double err) {
    const double q = a.order == 2 ? 3.0 : 2.0;
    if (ev == Ev::accept) {
      t = a.t_new, dt2 = dt1, dt1 = a.dt, k = k_attempt + 1, ++accepted, consecutive = 0;
      if (a.ends_on_break) k = 0;
      if (anchored) {
        if (std::binary_search(stops.begin(), stops.end(), t)) anchor = t, j = 0;
        else ++j;
      }
      if (adaptive) {
        const double f = err == 0 ? 2.0 : clip(0.9 * std::pow(o.rtol / err, 1.0 / q), 0.5, 2.0);
        h = std::min(2 * a.dt, std::max(o.min_step_s, std::min(o.max_step_s, a.dt * f)));
      }
      return;
    }
    if ((ev == Ev::newton && !adaptive) || ev == Ev::newton_fatal) {
      ++newton;
      expect_stop = tc::StopReason::newton_failed;
      return;
    }
    if (ev == Ev::newton) ++newton;
    ++rejected, ++consecutive;
    if (consecutive >= o.rejection_limit) {
      expect_stop = tc::StopReason::rejection_limit;
      return;
    }
    const double r = ev == Ev::newton ? 0.5 * a.dt
                                      : a.dt * (std::isfinite(err) ? clip(0.9 * std::pow(o.rtol / err, 1.0 / q), 0.25, 0.9)
                                                                   : 0.25);
    if (r < o.min_step_s) {
      expect_stop = tc::StopReason::step_underflow;
      return;
    }
    h = r;
  }
};

// Drives a controller with a decision function; checks every attempt; returns the attempts with their events.
static std::vector<Step> drive(const tc::ControllerOptions& o, const std::function<std::pair<Ev, double>(const tc::Attempt&)>& decide,
                               const std::string& tag, int max_attempts = 200000) {
  tc::Controller c(o);
  Checker ck(o, tag);
  std::vector<Step> steps;
  check(c.fixed() == !ck.adaptive, tag + ": fixed()");
  check(c.options().first_step_s == ck.o.first_step_s && c.options().max_step_s == ck.o.max_step_s &&
            c.options().min_step_s == ck.o.min_step_s,
        tag + ": options() carry the limits: first " + str(c.options().first_step_s) + "/" + str(ck.o.first_step_s) +
            ", max " + str(c.options().max_step_s) + "/" + str(ck.o.max_step_s) + ", min " + str(c.options().min_step_s) +
            "/" + str(ck.o.min_step_s));
  check(c.breaks() == ck.breaks && c.save_times() == ck.saves, tag + ": breaks() and save_times() in range, sorted");
  int n = 0, bad_proposal = 0;
  while (!c.done() && n++ < max_attempts) {
    const double hp = ck.expected_proposal();
    if (!(c.proposed_step() == hp || rel_close(c.proposed_step(), hp, 1e-14))) ++bad_proposal;
    const tc::Attempt a = c.next();
    ck.attempt(a);
    std::pair<Ev, double> d = decide(a);
    if (d.first == Ev::accept || d.first == Ev::reject) {
      const bool ok = c.acceptable(d.second);
      if (ck.adaptive) check(ok == (d.second <= o.rtol), tag + ": acceptable(err) is err <= rtol");
      else check(ok, tag + ": every step is acceptable with fixed steps");
      d.first = ok ? Ev::accept : Ev::reject;
    }
    switch (d.first) {
      case Ev::accept: c.accept(d.second); break;
      case Ev::reject: c.reject(d.second); break;
      case Ev::newton: c.newton_failed(true); break;
      case Ev::newton_fatal: c.newton_failed(false); break;
    }
    ck.after(a, d.first, d.second);
    steps.push_back({a, d.first, d.second});
    if (ck.expect_stop != tc::StopReason::none) break;
  }
  check(bad_proposal == 0, tag + ": proposed_step() before each attempt (" + std::to_string(bad_proposal) + " wrong)");
  check(c.stop_reason() == ck.expect_stop,
        tag + ": stop reason '" + tc::name(c.stop_reason()) + "', expected '" + tc::name(ck.expect_stop) + "'");
  check(c.done(), tag + ": done() at the end");
  check(c.proposed_step() == 0.0, tag + ": proposed_step() is 0 once the run is done");
  check(c.accepted() == ck.accepted && c.rejected() == ck.rejected && c.newton_failures() == ck.newton,
        tag + ": counts accepted " + std::to_string(c.accepted()) + "/" + std::to_string(ck.accepted) + ", rejected " +
            std::to_string(c.rejected()) + "/" + std::to_string(ck.rejected) + ", newton " +
            std::to_string(c.newton_failures()) + "/" + std::to_string(ck.newton));
  if (ck.expect_stop == tc::StopReason::none) {
    check(c.t() == o.t_end_s, tag + ": ends exactly at t_end");
    std::vector<double> ends;
    for (const Step& s : steps)
      if (s.ev == Ev::accept) ends.push_back(s.a.t_new);
    for (double p : ck.stops)
      check(std::binary_search(ends.begin(), ends.end(), p), tag + ": a step ends exactly on " + str(p));
  }
  check(throws<std::logic_error>([&] { c.next(); }), tag + ": next() after the end throws");
  return steps;
}

static void test_controller_scripts() {
  // random adaptive scripts: accepted, rejected (incl. NaN, inf), Newton failures; breaks and saved times
  std::mt19937_64 rng(2026);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  for (int run = 0; run < 60; ++run) {
    tc::ControllerOptions o;
    o.t_end_s = 1.0 + 3 * U(rng);
    o.order = run % 3 == 0 ? 1 : 2;
    o.rtol = 1e-3;
    o.rejection_limit = 1000;
    if (run % 2) o.min_step_s = 1e-12;
    for (int i = 0; i < 4; ++i) o.breaks_s.push_back(o.t_end_s * (1.2 * U(rng) - 0.1));
    for (int i = 0; i < 3; ++i) o.save_times_s.push_back(o.t_end_s * (1.2 * U(rng) - 0.1));
    if (run % 5 == 0) o.save_times_s.push_back(o.breaks_s[0]);  // a saved time on a break
    if (run % 7 == 0) o.period_s = o.t_end_s / 3;
    const auto decide = [&](const tc::Attempt&) -> std::pair<Ev, double> {
      const double r = U(rng);
      if (r < 0.04) return {Ev::newton, 0};
      if (r < 0.30) return {Ev::accept, 0.0};
      if (r < 0.65) return {Ev::accept, o.rtol * (0.01 + 0.99 * U(rng))};
      if (r < 0.67) return {Ev::reject, kNaN};
      if (r < 0.68) return {Ev::reject, kInf};
      return {Ev::reject, o.rtol * (1.0 + 99 * U(rng) * U(rng))};
    };
    drive(o, decide, "random adaptive run " + std::to_string(run));
  }
  // fixed steps: uniform (steps, step_s) and lists, with breaks and saved times
  for (int run = 0; run < 20; ++run) {
    tc::ControllerOptions o;
    o.t_end_s = 2.0;
    o.order = run % 2 ? 1 : 2;
    o.breaks_s = {0.31 + 0.01 * run, 1.5};
    o.save_times_s = {0.9, 2.0};
    if (run % 4 == 1) o.save_times_s.push_back(0.9 + 1e-6);
    if (run % 4 == 3) o.save_times_s.push_back(1.2 + 3e-7 * run);
    if (run % 3 == 0) o.steps = 17 + run;
    else if (run % 3 == 1) o.step_s = 0.013 * (1 + run);
    else for (int i = 1; i <= 40; ++i) o.steps_s.push_back(2.0 * std::pow(i / 40.0, 1.5));
    drive(o, [&](const tc::Attempt&) { return std::make_pair(Ev::accept, U(rng)); }, "fixed-step run " + std::to_string(run));
  }
}

static void test_controller_hand() {
  // (a) step_s 0.03, break at 0.1, t_end 1: 0.03, 0.06, then 0.04 is left (below two steps): 0.08, 0.1; restart at
  //     the break: two Euler steps, BDF2 from the third; the step before the break is BDF2 with ratio 2/3.
  {
    tc::ControllerOptions o;
    o.t_end_s = 1.0;
    o.step_s = 0.03;
    o.breaks_s = {0.1};
    o.order = 2;
    const std::vector<Step> s = drive(o, [](const tc::Attempt&) { return std::make_pair(Ev::accept, 0.5); }, "hand (a)");
    check(s.size() == 34, "hand (a): 34 steps, got " + std::to_string(s.size()));
    if (s.size() == 34) {
      check(rel_close(s[0].a.t_new, 0.03, 1e-15) && rel_close(s[1].a.t_new, 0.06, 1e-15) &&
                rel_close(s[2].a.t_new, 0.08, 1e-14) && s[3].a.t_new == 0.1 && s[3].a.ends_on_break,
            "hand (a): 0.03, 0.06, 0.08, then exactly 0.1");
      check(s[0].a.order == 1 && s[1].a.order == 1 && s[2].a.order == 2 && s[3].a.order == 2 && s[4].a.order == 1 &&
                s[5].a.order == 1 && s[6].a.order == 2,
            "hand (a): orders 1 1 2 2 | 1 1 2");
      check(rel_close(s[2].a.bdf.beta, (4.0 / 9) / (5.0 / 3), 1e-14), "hand (a): BDF2 at ratio 2/3: beta = (4/9)/(5/3)");
      check(s[33].a.t_new == 1.0 && s[33].a.ends_on_end, "hand (a): last step ends exactly at 1");
    }
  }
  // (b) adaptive, t_end 1, first step 1/64, rtol 1e-3, no breaks; errors 0, rtol, 8 rtol (rejected), rtol/8, then 0:
  //     dt 1/64; 1/32 (factor 2); 0.9/32 (factor 0.9); rejected at BDF2 with q = 3: factor 0.9 (1/8)^(1/3) = 0.45;
  //     accepted: factor 0.9 * 8^(1/3) = 1.8; then doubling until max_step_s = 0.05.
  {
    tc::ControllerOptions o;
    o.t_end_s = 1.0;
    o.first_step_s = 1.0 / 64;
    o.rtol = 1e-3;
    std::vector<double> errs{0.0, 1e-3, 8e-3, 1e-3 / 8};
    std::size_t i = 0;
    const std::vector<Step> s = drive(o, [&](const tc::Attempt&) {
      const double e = i < errs.size() ? errs[i] : 0.0;
      ++i;
      return std::make_pair(e <= o.rtol ? Ev::accept : Ev::reject, e);
    }, "hand (b)");
    check(s.size() > 6, "hand (b): steps");
    if (s.size() > 6) {
      const double d3 = 0.9 / 32, d4 = d3 * 0.45, d5 = d4 * 1.8;
      check(s[0].a.dt == 1.0 / 64 && s[1].a.dt == 1.0 / 32 && rel_close(s[2].a.dt, d3, 1e-14) &&
                rel_close(s[3].a.dt, d4, 1e-13) && rel_close(s[4].a.dt, d5, 1e-13) && rel_close(s[5].a.dt, 2 * d5, 1e-13),
            "hand (b): dt 1/64, 1/32, 0.9/32, rejected, 0.45 of it, 1.8 of that, doubled");
      check(s[1].a.order == 1 && rel_close(s[1].a.theta, 0.4, 1e-15) && s[2].a.order == 2 && s[2].ev == Ev::reject &&
                s[3].a.t == s[2].a.t && s[3].a.order == 2,
            "hand (b): second step Euler with theta 2/5; third BDF2, rejected and retried from the same time");
      double mx = 0;
      for (const Step& x : s) mx = std::max(mx, x.a.dt);
      check(rel_close(mx, 0.05, 1e-15), "hand (b): steps grow to max_step_s = t_end/20");
    }
  }
  // (c) rejection limit: every attempt rejected with a huge error: factor 0.25 (exact); the 12th stops the run
  {
    tc::ControllerOptions o;
    o.t_end_s = 1.0;
    o.first_step_s = 1e-2;
    o.min_step_s = 1e-12;
    const std::vector<Step> s = drive(o, [](const tc::Attempt&) { return std::make_pair(Ev::reject, 1e3); }, "hand (c)");
    check(s.size() == 12, "hand (c): 12 attempts before rejection_limit");
    bool ok = true;
    for (std::size_t j = 0; j < s.size(); ++j) ok = ok && s[j].a.dt == 1e-2 * std::pow(0.25, double(j)) && s[j].a.t == 0;
    check(ok, "hand (c): retries at 1/4 of the previous attempt");
  }
  // (d) step underflow: min_step 1e-3, first 1e-2: 2.5e-3 is tried, 6.25e-4 is below the minimum
  {
    tc::ControllerOptions o;
    o.t_end_s = 1.0;
    o.first_step_s = 1e-2;
    o.min_step_s = 1e-3;
    const std::vector<Step> s = drive(o, [](const tc::Attempt&) { return std::make_pair(Ev::reject, 1e3); }, "hand (d)");
    check(s.size() == 2, "hand (d): two attempts before step_underflow");
  }
  // (e) Newton failures: a retry halves the step and counts as a rejection; a fatal failure stops; fixed steps stop
  {
    tc::ControllerOptions o;
    o.t_end_s = 1.0;
    o.first_step_s = 1e-2;
    int i = 0;
    const std::vector<Step> s = drive(o, [&](const tc::Attempt&) {
      ++i;
      return std::make_pair(i == 1 ? Ev::newton : (i < 5 ? Ev::accept : Ev::newton_fatal), 0.0);
    }, "hand (e)");
    check(s.size() == 5 && s[1].a.dt == 5e-3 && s[1].a.t == 0, "hand (e): halved after a Newton failure, then stopped");
    tc::ControllerOptions f;
    f.t_end_s = 1.0;
    f.steps = 10;
    int j = 0;
    const std::vector<Step> sf = drive(f, [&](const tc::Attempt&) {
      return std::make_pair(++j == 3 ? Ev::newton : Ev::accept, 0.0);
    }, "hand (e) fixed");
    check(sf.size() == 3, "hand (e): a Newton failure with fixed steps stops the run");
  }
  // (f) consecutive rejections reset on an accepted step: 11 rejections, an accepted step, 11 rejections
  {
    tc::ControllerOptions o;
    o.t_end_s = 1.0;
    o.first_step_s = 1e-2;
    int i = 0;
    const std::vector<Step> s = drive(o, [&](const tc::Attempt&) {
      ++i;
      return std::make_pair((i == 12 || i > 23) ? Ev::accept : Ev::reject, (i == 12 || i > 23) ? 0.0 : 1.01e-3);
    }, "hand (f)");
    check(!s.empty() && s.back().a.t_new == 1.0, "hand (f): 22 rejections in two runs of 11 do not stop the run");
  }
  // (g) uniform steps = 10 land on t_end; steps_s merges breaks and saved times and appends t_end
  {
    tc::ControllerOptions o;
    o.t_end_s = 1.0;
    o.steps = 10;
    const std::vector<Step> s = drive(o, [](const tc::Attempt&) { return std::make_pair(Ev::accept, kNaN); }, "hand (g)");
    check(s.size() == 10 && s.back().a.t_new == 1.0, "hand (g): 10 equal steps");
    tc::ControllerOptions l;
    l.t_end_s = 1.0;
    l.steps_s = {0.25, 0.5};
    l.breaks_s = {0.3};
    l.save_times_s = {0.75, 0.5};
    const std::vector<Step> sl = drive(l, [](const tc::Attempt&) { return std::make_pair(Ev::accept, 0.0); }, "hand (g) list");
    std::vector<double> ends;
    for (const Step& x : sl) ends.push_back(x.a.t_new);
    check(ends == std::vector<double>({0.25, 0.3, 0.5, 0.75, 1.0}), "hand (g): list steps 0.25 0.3 0.5 0.75 1");
  }
  // (h) defaults: first step 1e-3 of the first waveform segment, max t_end/20 or period/40, min 1e-10 t_end
  {
    const tc::Limits a = tc::default_limits(10.0, {12.0, 5.0, -1.0, 2.0}, 0.0);
    check(rel_close(a.first_step_s, 2e-3, 1e-15) && rel_close(a.max_step_s, 0.5, 1e-15) && rel_close(a.min_step_s, 1e-9, 1e-15),
          "default_limits without a period");
    const tc::Limits b = tc::default_limits(10.0, {}, 0.4);
    check(rel_close(b.first_step_s, 1e-2, 1e-15) && rel_close(b.max_step_s, 0.01, 1e-15), "default_limits with a period");
    const tc::Limits c = tc::default_limits(10.0, {2.0}, 0.04);
    check(rel_close(c.max_step_s, 1e-3, 1e-15) && rel_close(c.first_step_s, 1e-3, 1e-15),
          "default_limits: the first step is at most the maximum");
    tc::ControllerOptions o;
    o.t_end_s = 10.0;
    o.breaks_s = {2.0};
    tc::Controller ctl(o);
    check(rel_close(ctl.next().dt, 2e-3, 1e-15) && ctl.proposed_step() == ctl.next().dt, "first attempt uses the default");
    // a break at 1 ns in a 1 s run: first step 1e-12; the minimum is the resolution floor 64 eps (1.4e-14), not 1e-10,
    // so the first step can be rejected (it was a step underflow at t = 0 with min 1e-10)
    const double floor1 = 64 * std::numeric_limits<double>::epsilon();
    const tc::Limits e = tc::default_limits(1.0, {1e-9, 0.5}, 0.0);
    check(rel_close(e.first_step_s, 1e-12, 1e-15) && e.min_step_s == floor1 && rel_close(e.max_step_s, 0.05, 1e-15),
          "default_limits with a break at 1e-9: first 1e-12, min 64 eps: " + str(e.first_step_s) + " " + str(e.min_step_s));
    // saved times 1e-6 apart: min = 1e-6 * 1e-6
    const tc::Limits f = tc::default_limits(1.0, {}, 0.0, {0.5, 0.5 + 1e-6, 2.0});
    check(rel_close(f.min_step_s, 1e-6 * ((0.5 + 1e-6) - 0.5), 1e-15) && rel_close(f.first_step_s, 1e-3, 1e-15),
          "default_limits: the minimum scales with the smallest gap between stop points, saved times included");
    // the first segment shorter than 1e3 minimum steps: the default first step is raised to the minimum
    const tc::Limits h = tc::default_limits(1.0, {1e-13}, 0.0);
    check(h.min_step_s == floor1 && h.first_step_s == floor1, "default first step never below the minimum step");
    check(throws<std::invalid_argument>([] { tc::default_limits(1.0, {}, kNaN); }) &&
              throws<std::invalid_argument>([] { tc::default_limits(1.0, {}, -1.0); }),
          "default_limits refuses a NaN or negative period");
    tc::ControllerOptions ns;
    ns.t_end_s = 1.0;
    ns.breaks_s = {1e-9, 0.5};
    int i = 0;
    const std::vector<Step> s = drive(ns, [&](const tc::Attempt&) {
      ++i;
      return std::make_pair(i <= 3 ? Ev::reject : Ev::accept, i <= 3 ? 2e-3 : 1e-4);
    }, "hand (h) break at 1 ns");
    check(!s.empty() && s.back().a.t_new == 1.0, "a break at 1 ns: three rejections of the first step, then the run completes");
    // a given minimum step is capped at 1e-3 of the smallest gap
    tc::ControllerOptions u;
    u.t_end_s = 1.0;
    u.min_step_s = 1e-3;
    u.save_times_s = {0.5, 0.5001};
    check(rel_close(tc::Controller(u).options().min_step_s, 1e-3 * (0.5001 - 0.5), 1e-15),
          "a given min_step_s is capped at 1e-3 of the smallest gap");
    u.save_times_s.clear();
    check(tc::Controller(u).options().min_step_s == 1e-3, "a given min_step_s is kept when the gaps allow it");
  }
  // (i) misuse
  {
    tc::ControllerOptions o;
    o.t_end_s = 1.0;
    o.rtol = 1e-3;
    tc::Controller c(o);
    check(throws<std::logic_error>([&] { c.accept(2e-3); }), "accept() above rtol throws");
    check(throws<std::logic_error>([&] { c.reject(1e-4); }), "reject() within rtol throws");
    check(throws<std::invalid_argument>([&] { c.acceptable(-1.0); }), "a negative error throws");
    check(!c.acceptable(kNaN) && !c.acceptable(kInf) && c.acceptable(0.0) && c.acceptable(1e-3), "acceptable() edge values");
    tc::ControllerOptions f = o;
    f.steps = 4;
    tc::Controller cf(f);
    check(throws<std::logic_error>([&] { cf.reject(1.0); }), "reject() with fixed steps throws");
    auto bad = [](std::function<void(tc::ControllerOptions&)> edit) {
      tc::ControllerOptions x;
      x.t_end_s = 1.0;
      edit(x);
      return throws<std::invalid_argument>([&] { tc::Controller c2(x); });
    };
    check(bad([](tc::ControllerOptions& x) { x.t_end_s = 0; }), "t_end 0 throws");
    check(bad([](tc::ControllerOptions& x) { x.t_end_s = kInf; }), "t_end inf throws");
    check(bad([](tc::ControllerOptions& x) { x.order = 3; }), "order 3 throws");
    check(bad([](tc::ControllerOptions& x) { x.rtol = 0; }), "rtol 0 throws");
    check(bad([](tc::ControllerOptions& x) { x.rejection_limit = 0; }), "rejection_limit 0 throws");
    check(bad([](tc::ControllerOptions& x) { x.steps = 4, x.step_s = 0.1; }), "two fixed-step modes throw");
    check(bad([](tc::ControllerOptions& x) { x.steps_s = {0.5, 0.4}; }), "decreasing steps_s throws");
    check(bad([](tc::ControllerOptions& x) { x.steps_s = {0.5, 1.5}; }), "steps_s beyond t_end throws");
    check(bad([](tc::ControllerOptions& x) { x.steps_s = {0.0, 0.5}; }), "steps_s at 0 throws");
    check(bad([](tc::ControllerOptions& x) { x.breaks_s = {kNaN}; }), "NaN break throws");
    check(bad([](tc::ControllerOptions& x) { x.min_step_s = 0.5, x.max_step_s = 0.1; }), "min above max throws");
    check(bad([](tc::ControllerOptions& x) { x.first_step_s = 0.4, x.max_step_s = 0.01; }), "first_step_s above max_step_s throws");
    check(bad([](tc::ControllerOptions& x) { x.first_step_s = 1e-6, x.min_step_s = 1e-5; }), "first_step_s below min_step_s throws");
    check(bad([](tc::ControllerOptions& x) { x.min_step_s = 1e-30; }), "min_step_s below the time resolution throws");
    check(bad([](tc::ControllerOptions& x) { x.t_end_s = 1e3, x.min_step_s = 1e-12; }),
          "min_step_s below 64 eps t_end throws (1e-12 at t_end 1e3)");
    check(!bad([](tc::ControllerOptions& x) { x.min_step_s = 1e-13; }), "min_step_s 1e-13 at t_end 1 is accepted");
    check(bad([](tc::ControllerOptions& x) { x.period_s = kNaN; }), "NaN period_s throws");
    check(bad([](tc::ControllerOptions& x) { x.period_s = -1.0; }), "negative period_s throws");
    check(bad([](tc::ControllerOptions& x) { x.min_step_s = -1.0; }), "negative min_step_s throws");
    check(std::string(tc::name(tc::StopReason::none)).empty() &&
              std::string(tc::name(tc::StopReason::step_underflow)) == "step_underflow" &&
              std::string(tc::name(tc::StopReason::rejection_limit)) == "rejection_limit" &&
              std::string(tc::name(tc::StopReason::newton_failed)) == "newton_failed",
          "stop reason names");
  }
}

// Fixed-step modes never take a BDF2 step above the ratio cap: a step longer than 2 dt_prev (1 + 1e-9) restarts the
// order (backward Euler measured against half steps, then the linear predictor, BDF2 from the third step). Two saved
// times 1e-6 apart give a sliver step followed by a full one (ratio 1e4 with step_s 0.01).
static void test_fixed_ratio_restart() {
  auto acc = [](const tc::Attempt&) { return std::make_pair(Ev::accept, 0.0); };
  auto at = [](const std::vector<Step>& s, double t0) -> const tc::Attempt* {
    for (const Step& x : s)
      if (x.a.t == t0) return &x.a;
    return nullptr;
  };
  {
    tc::ControllerOptions o;
    o.t_end_s = 1.0;
    o.step_s = 0.01;
    o.save_times_s = {0.5, 0.5 + 1e-6};
    const std::vector<Step> s = drive(o, acc, "ratio restart, step_s");
    const tc::Attempt* sliver = at(s, 0.5);
    const tc::Attempt* longs = at(s, 0.5 + 1e-6);
    check(sliver && sliver->order == 2 && sliver->t_new == 0.5 + 1e-6, "step_s: the sliver step (ratio 1e-4) stays BDF2");
    check(longs && longs->since_restart == 0 && longs->order == 1 && longs->reference == tc::Reference::half_steps &&
              longs->t_new == (0.5 + 1e-6) + 0.01,
          "step_s: the step after the sliver restarts (Euler, half steps) on the grid anchored at the saved time");
    const tc::Attempt* n1 = longs ? at(s, longs->t_new) : nullptr;
    const tc::Attempt* n2 = n1 ? at(s, n1->t_new) : nullptr;
    check(n1 && n2 && n1->since_restart == 1 && n1->order == 1 && n2->since_restart == 2 && n2->order == 2,
          "step_s: then the linear-predictor Euler step, then BDF2");
  }
  {
    tc::ControllerOptions o;
    o.t_end_s = 1.0;
    o.steps_s = {0.25, 0.5, 0.75, 1.0};
    o.save_times_s = {0.5 + 1e-7};
    const std::vector<Step> s = drive(o, acc, "ratio restart, steps_s");
    const tc::Attempt* a = at(s, 0.5 + 1e-7);
    check(a && a->since_restart == 0 && a->order == 1 && a->t_new == 0.75, "steps_s: the step after a saved time 1e-7 later restarts");
  }
  {
    tc::ControllerOptions o;
    o.t_end_s = 1.0;
    o.steps = 100;
    o.order = 2;
    o.save_times_s = {0.5, 0.5 + 1e-6};
    const std::vector<Step> s = drive(o, acc, "ratio restart, steps");
    const tc::Attempt* a = at(s, 0.5 + 1e-6);
    check(a && a->since_restart == 0 && a->t_new == 51 * 1.0 / 100, "steps = N: restart after the sliver, back on the grid");
    int bdf2 = 0;
    for (const Step& x : s) bdf2 += x.a.order == 2;
    check(bdf2 == 100 + 1 - 2 - 2, "steps = N: all other steps after the two-Euler starts are BDF2 (" + std::to_string(bdf2) + ")");
  }
}

// steps = N: step ends (k t_end)/N exactly, t_end last, exactly N steps, without accumulated rounding (the drift of
// t + h made N + 1 steps with a split pair at N = 1e5). step_s: anchor + j h, the same count.
static void test_uniform_exact() {
  struct C {
    double t_end;
    int n;
  };
  for (const C& c : {C{1.0, 100000}, C{0.3, 100000}, C{7.7e-3, 1000000}, C{1.0, 1000000}}) {
    tc::ControllerOptions o;
    o.t_end_s = c.t_end;
    o.steps = c.n;
    tc::Controller ctl(o);
    long long k = 0, wrong = 0, restarts = 0;
    while (!ctl.done()) {
      const tc::Attempt a = ctl.next();
      ++k;
      const double want = k == c.n ? c.t_end : k * c.t_end / c.n;
      if (a.t_new != want) ++wrong;
      if (k > 2 && a.order != 2) ++restarts;
      ctl.accept(0.0);
      if (k > c.n) break;
    }
    check(k == c.n && wrong == 0 && restarts == 0 && ctl.t() == c.t_end,
          "steps = " + std::to_string(c.n) + " on t_end " + str(c.t_end) + ": " + std::to_string(k) + " steps, " +
              std::to_string(wrong) + " off the grid (k t_end)/N, " + std::to_string(restarts) + " restarts");
  }
  for (const C& c : {C{1.0, 100000}, C{0.3, 100000}}) {
    tc::ControllerOptions o;
    o.t_end_s = c.t_end;
    o.step_s = c.t_end / c.n;
    tc::Controller ctl(o);
    long long k = 0;
    double hmin = kInf, hmax = 0;
    while (!ctl.done() && k <= c.n) {
      const tc::Attempt a = ctl.next();
      ++k;
      hmin = std::min(hmin, a.dt), hmax = std::max(hmax, a.dt);
      ctl.accept(0.0);
    }
    check(k == c.n && hmin > 0.999 * o.step_s && hmax < 1.001 * o.step_s,
          "step_s = t_end/" + std::to_string(c.n) + ": " + std::to_string(k) + " steps of " + str(hmin) + " to " + str(hmax));
  }
}

// A replay of the accepted steps of an adaptive run (steps_s) reproduces every attempt bitwise.
static void test_replay() {
  std::mt19937_64 rng(5);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  for (int run = 0; run < 10; ++run) {
    tc::ControllerOptions o;
    o.t_end_s = 3.0;
    o.order = 2;
    o.breaks_s = {0.7, 0.7 + 1e-3 * run, 2.2};
    o.save_times_s = {1.3, 2.9};
    const std::vector<Step> s = drive(o, [&](const tc::Attempt&) -> std::pair<Ev, double> {
      const double r = U(rng);
      if (r < 0.1) return {Ev::reject, 5e-3};
      if (r < 0.13) return {Ev::newton, 0};
      return {Ev::accept, 1e-4 * U(rng)};
    }, "replay source " + std::to_string(run));
    check(!s.empty() && s.back().ev == Ev::accept && s.back().a.t_new == o.t_end_s, "replay source run completes");
    std::vector<tc::Attempt> acc;
    for (const Step& x : s)
      if (x.ev == Ev::accept) acc.push_back(x.a);
    tc::ControllerOptions r = o;
    for (const tc::Attempt& a : acc) r.steps_s.push_back(a.t_new);
    tc::Controller c(r);
    bool same = true;
    for (const tc::Attempt& a : acc) {
      const tc::Attempt b = c.next();
      same = same && b.t == a.t && b.t_new == a.t_new && b.dt == a.dt && b.order == a.order && b.bdf.alpha == a.bdf.alpha &&
             b.bdf.beta == a.bdf.beta && b.theta == a.theta && b.predictor == a.predictor && b.exponent == a.exponent &&
             b.reference == a.reference && b.since_restart == a.since_restart && b.ends_on_break == a.ends_on_break &&
             b.ends_on_save == a.ends_on_save && b.ends_on_end == a.ends_on_end;
      c.accept(kNaN);
    }
    check(same && c.done() && c.stop_reason() == tc::StopReason::none, "replay " + std::to_string(run) + " is bitwise equal");
  }
}

// ------------------------------------------------------------------ 5. y' = -lambda y: orders on variable steps
static double solve_decay(int order, const std::vector<double>& ends, double lambda) {
  tc::ControllerOptions o;
  o.t_end_s = ends.back();
  o.order = order;
  o.steps_s = ends;
  tc::Controller c(o);
  double y = 1.0, dy = 0.0;
  while (!c.done()) {
    const tc::Attempt a = c.next();
    // (alpha (y_{n+1} - y_n) - beta dy_n)/dt = -lambda y_{n+1}
    const double yn = (a.bdf.alpha * y + a.bdf.beta * dy) / (a.bdf.alpha + lambda * a.dt);
    dy = yn - y;
    y = yn;
    c.accept(0.0);
  }
  return y;
}
static void test_decay_orders() {
  const double lambda = 2.0, T = 1.0, exact = std::exp(-lambda * T);
  // steps alternating in the ratio 1 : 2, and steps graded geometrically (ratios up to about 1.9)
  auto alternating = [&](int pairs) {
    std::vector<double> e;
    const double h = T / (3.0 * pairs);
    double t = 0;
    for (int i = 0; i < pairs; ++i) {
      t += h, e.push_back(t);
      t += 2 * h, e.push_back(i + 1 == pairs ? T : t);
    }
    return e;
  };
  auto graded = [&](int n) {
    std::vector<double> e;
    for (int i = 1; i <= n; ++i) {
      const double x = double(i) / n;
      e.push_back(i == n ? T : T * (x + 0.3 * std::sin(6.283185307179586 * x * 3) / (6.283185307179586 * 3)));
    }
    return e;
  };
  for (int kind = 0; kind < 2; ++kind) {
    double err[2][3];
    for (int order = 1; order <= 2; ++order)
      for (int lvl = 0; lvl < 3; ++lvl) {
        const int n = 20 << lvl;
        err[order - 1][lvl] = std::fabs(solve_decay(order, kind == 0 ? alternating(n) : graded(4 * n), lambda) - exact);
      }
    const std::string what = kind == 0 ? "alternating 1:2 steps" : "graded steps";
    for (int order = 1; order <= 2; ++order) {
      const double p1 = std::log2(err[order - 1][0] / err[order - 1][1]), p2 = std::log2(err[order - 1][1] / err[order - 1][2]);
      const double lo = order == 1 ? 0.95 : 1.9, hi = order == 1 ? 1.05 : 2.1;
      check(p1 > lo && p1 < hi && p2 > lo && p2 < hi,
            "y' = -lambda y, " + what + ": observed order " + str(p1) + ", " + str(p2) + " at order " + std::to_string(order));
    }
  }
}

// ------------------------------------------------------------------ 6. ratio cap: modified energy of BDF2 steps
static void test_ratio_cap_energy() {
  std::mt19937_64 rng(99);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  const double c = 2.0 / 3.0;  // rho_max^2 / (2 (1 + rho_max)) at rho_max = 2
  for (double lambda : {1e-2, 1.0, 1e2, 1e5}) {
    for (int run = 0; run < 5; ++run) {
      tc::ControllerOptions o;
      o.t_end_s = 1.0;
      o.order = 2;
      o.first_step_s = 1e-4;
      o.max_step_s = 0.2;
      o.min_step_s = 1e-13;
      o.rejection_limit = 1000;
      o.save_times_s = {0.37, 0.71};
      tc::Controller ctl(o);
      double y = 1.0, dy = 0.0, dtp = 0.0;
      int bdf2 = 0, bad = 0, guard = 0;
      double worst = 0;
      while (!ctl.done() && guard++ < 100000) {
        const tc::Attempt a = ctl.next();
        const double r = U(rng);
        if (r < 0.25) {  // force a rejection: steps shrink, then grow by 2 per accepted step
          ctl.reject(o.rtol * (1 + 1000 * U(rng)));
          continue;
        }
        const double yn = (a.bdf.alpha * y + a.bdf.beta * dy) / (a.bdf.alpha + lambda * a.dt);
        if (a.order == 2) {
          ++bdf2;
          const double vn = dy / dtp, v1 = (yn - y) / a.dt;
          const double E0 = 0.5 * lambda * y * y + c * dtp * vn * vn, E1 = 0.5 * lambda * yn * yn + c * a.dt * v1 * v1;
          const double lhs = E1 - E0 + (1 - c) * a.dt * v1 * v1;
          worst = std::max(worst, lhs / E0);
          if (lhs > 1e-12 * E0) ++bad;
        }
        dy = yn - y, y = yn, dtp = a.dt;
        ctl.accept(r < 0.6 ? 0.0 : o.rtol * U(rng));
      }
      check(bdf2 > 20 && bad == 0, "ratio cap 2: E~_{n+1} - E~_n + (1 - c) dt v^2 <= 0 on every BDF2 step (lambda " + str(lambda) +
                                       ", " + std::to_string(bdf2) + " BDF2 steps, " + std::to_string(bad) +
                                       " violations, worst " + str(worst) + ")");
    }
  }
}

// Zero stability of the capped steps: with lambda -> 0 a perturbation delta of one value propagates through the BDF2
// increments by the factor beta/alpha = rho^2 / (1 + 2 rho), at most 4/5 for rho <= 2, so the perturbation of every
// later value stays below delta / (1 - 4/5) = 5 delta. The controller grows the step by 2 per accepted step (error 0)
// from 1e-6 s to 1e3 s, about 30 steps at the cap. A cap of 4 gives 16/9 per step: amplification ~1e4.
static double perturbation_amplification(bool perturb) {
  tc::ControllerOptions o;
  o.t_end_s = 1e4;
  o.order = 2;
  o.first_step_s = 1e-6;
  o.max_step_s = 1e3;
  o.min_step_s = 1e-9;
  tc::Controller c(o);
  const double lambda = 1e-9, delta = 1e-6;
  double y = 1.0, dy = 0.0;
  std::vector<double> out;
  while (!c.done()) {
    const tc::Attempt a = c.next();
    const double yn = (a.bdf.alpha * y + a.bdf.beta * dy) / (a.bdf.alpha + lambda * a.dt);
    dy = yn - y, y = yn;
    if (perturb && c.accepted() == 2) y += delta, dy += delta;
    out.push_back(y);
    c.accept(0.0);
  }
  static std::vector<double> base;
  if (!perturb) {
    base = out;
    return 0;
  }
  double amp = 0;
  for (std::size_t i = 0; i < out.size() && i < base.size(); ++i) amp = std::max(amp, std::fabs(out[i] - base[i]) / delta);
  return amp;
}
static void test_ratio_cap_zero_stability() {
  perturbation_amplification(false);
  const double amp = perturbation_amplification(true);
  check(amp >= 1.0 && amp < 5.01, "ratio cap 2: a perturbation is amplified at most 5 times (parasitic root 4/5): " + str(amp));
}

// ------------------------------------------------------------------ 7. ledger
static void test_ledger_arithmetic() {
  // two work channels, two dissipation channels; steps: Euler, Euler, BDF2, BDF2
  tc::Ledger L(2, 2, 5.0);
  tc::LedgerStep s1;
  s1.order = 1, s1.dt = 0.5;
  s1.work_end = {10.0, -2.0};
  s1.work_increment = 1.0;
  s1.potential = 9.0;  // dG = 4
  s1.power = {6.0, 4.0};  // dt P = 3, 2
  s1.dissipation_increment = 0.25;
  s1.numerical_dissipation = 0.5;  // R = 10 - 2 + 1 - 4 - 3 - 2 - 0.25 - 0.5 = -0.75; largest term 10
  L.step(s1);
  check(rel_close(L.last_balance_residual(), 0.075, 1e-15), "Euler residual |R| / largest term = 0.75/10: " + str(L.last_balance_residual()));
  tc::LedgerStep s2 = s1;
  s2.work_end = {3.0, 1.0};
  s2.work_start.clear();
  s2.work_increment = 0.0;
  s2.potential = 10.0;  // dG = 1
  s2.power = {2.0, 0.0};  // dt P = 1
  s2.dissipation_increment = 0.0;
  s2.numerical_dissipation = 2.0;  // R = 4 - 1 - 1 - 2 = 0
  L.step(s2);
  check(L.last_balance_residual() == 0.0, "Euler residual of a consistent step is 0");
  tc::LedgerStep s3;
  s3.order = 2, s3.dt = 0.25;
  s3.work_end = {4.0, 2.0};
  s3.work_start = {2.0, 0.0};  // trapezoid: 3, 1
  s3.work_increment = 0.5;
  s3.potential = 12.0;
  s3.power = {6.0, 2.0};  // trapezoid with (2, 0): 0.25 * 4 = 1, 0.25 * 1 = 0.25
  s3.dissipation_increment = 0.125;
  s3.numerical_dissipation = 99.0;  // ignored at order 2
  s3.source_rate = 8.5, s3.storage_rate = 0.5;  // R = 8.5 - 0.5 - 6 - 2 = 0
  L.step(s3);
  check(L.last_balance_residual() == 0.0, "BDF2 residual of a consistent rate identity is 0");
  tc::LedgerStep s4 = s3;
  s4.work_end = {0.0, 0.0};
  s4.work_start = {1.0, -1.0};  // 0.5, -0.5
  s4.work_increment = 0.0;
  s4.potential = 11.0;
  s4.power = {2.0, 2.0};  // with (6, 2): 0.25 * 4 = 1, 0.25 * 2 = 0.5
  s4.dissipation_increment = 0.0;
  s4.source_rate = 7.0, s4.storage_rate = 2.0;  // R = 7 - 2 - 4 = 1; largest 7
  L.step(s4);
  check(rel_close(L.last_balance_residual(), 1.0 / 7.0, 1e-15), "BDF2 residual 1/7");
  check(rel_close(L.balance_residual(), 1.0 / 7.0, 1e-15), "balance_residual is the largest step residual");
  // cumulative: work c0 = 10 + 3 + 3 + 0.5 = 16.5; c1 = -2 + 1 + 1 - 0.5 = -0.5; increments 1 + 0.5 = 1.5 -> 17.5
  check(rel_close(L.work(0), 16.5, 1e-15) && rel_close(L.work(1), -0.5, 1e-15) && rel_close(L.work_increments(), 1.5, 1e-15) &&
            rel_close(L.work(), 17.5, 1e-15),
        "work: end point for Euler steps, trapezoid in the increments for BDF2 steps");
  // dissipation c0 = 3 + 1 + 1 + 1 = 6; c1 = 2 + 0 + 0.25 + 0.5 = 2.75; increments 0.25 + 0 + 0.125 + 0 = 0.375
  check(rel_close(L.dissipation(0), 6.0, 1e-15) && rel_close(L.dissipation(1), 2.75, 1e-15) &&
            rel_close(L.dissipation_increments(), 0.375, 1e-15) && rel_close(L.dissipation(), 9.125, 1e-15),
        "dissipation: end point for Euler steps, trapezoid on the powers for BDF2 steps");
  check(L.potential() == 11.0 && L.potential_change() == 6.0 && rel_close(L.numerical_dissipation(), 2.5, 1e-15),
        "potential and numerical dissipation (Euler steps only)");
  check(rel_close(L.energy_defect(), 17.5 - 6.0 - 9.125, 1e-15) && rel_close(L.energy_defect_fraction(), 2.375 / 17.5, 1e-15) &&
            rel_close(L.numerical_dissipation_fraction(), 2.5 / 17.5, 1e-15) && L.steps() == 4,
        "energy defect and fractions (scale: the largest of |work|, |change of potential|, dissipation)");
  // stored energy falls without work: the fraction is taken on the largest of |work|, |change of potential| and the
  // dissipation (6 here), not on the work (0)
  {
    tc::Ledger D(1, 1, 10.0);
    tc::LedgerStep d;
    d.order = 1, d.dt = 0.5;
    d.work_end = {0.0};
    d.potential = 4.0;
    d.power = {11.0};
    d.numerical_dissipation = 0.5;  // 0 + 6 - 5.5 - 0.5 = 0
    D.step(d);
    check(D.last_balance_residual() == 0.0 && rel_close(D.energy_defect(), 0.5, 1e-15) &&
              rel_close(D.energy_defect_fraction(), 0.5 / 6.0, 1e-15) && rel_close(D.numerical_dissipation_fraction(), 0.5 / 6.0, 1e-15),
          "relaxation without work: defect 0.5, fraction 0.5/6");
  }
  // misuse
  tc::Ledger M(1, 1, 0.0);
  tc::LedgerStep b;
  b.order = 2, b.dt = 1;
  b.work_end = {1}, b.work_start = {1}, b.power = {1};
  check(throws<std::logic_error>([&] { M.step(b); }), "a BDF2 step without a previous step throws");
  b.order = 1;
  b.work_end = {1, 2};
  check(throws<std::invalid_argument>([&] { M.step(b); }), "wrong channel count throws");
  b.work_end = {1};
  b.dt = 0;
  check(throws<std::invalid_argument>([&] { M.step(b); }), "dt 0 throws");
  b.dt = 1, b.order = 3;
  check(throws<std::invalid_argument>([&] { M.step(b); }), "order 3 throws");
  tc::Ledger Z(0, 0, 0.0);
  check(Z.energy_defect_fraction() == 0.0 && Z.balance_residual() == 0.0, "empty ledger: zero fractions");
}

// Composite 5-point Gauss-Legendre (exact to round-off for the smooth integrands below)
static double gauss(const std::function<double(double)>& f, double a, double b, int pieces = 2000) {
  static const double x[5] = {0.0, 0.5384693101056831, -0.5384693101056831, 0.9061798459386640, -0.9061798459386640};
  static const double w[5] = {0.5688888888888889, 0.4786286704993665, 0.4786286704993665, 0.2369268850561891,
                              0.2369268850561891};
  double s = 0;
  const double h = (b - a) / pieces;
  for (int i = 0; i < pieces; ++i) {
    const double m = a + (i + 0.5) * h;
    for (int k = 0; k < 5; ++k) s += w[k] * f(m + 0.5 * h * x[k]);
  }
  return 0.5 * h * s;
}

struct CircuitRun {
  double work, joule, dG, defect_fraction, residual, energy_defect, numerical;
};
// R-C (rc = true): R q' + q/C = V; state q; potential q^2/2C; power R (Dq)^2 (dissipation from the rate).
// R-L (rc = false): L I' + R I = V, q' = I; potential L I^2/2; power R I^2 (dissipation from the state).
// Source work in increment form V . dq; the step equations are solved exactly with the attempt's coefficients.
static CircuitRun run_circuit(bool rc, int order, int steps, double T, double R, double X, const std::function<double(double)>& V) {
  tc::ControllerOptions o;
  o.t_end_s = T;
  o.order = order;
  o.steps = steps;
  tc::Controller c(o);
  tc::Ledger L(1, 1, 0.0);
  double x = 0, dx = 0, q = 0, dq = 0;  // x: q (R-C) or I (R-L)
  while (!c.done()) {
    const tc::Attempt a = c.next();
    const double al = a.bdf.alpha, be = a.bdf.beta, dt = a.dt, v1 = V(a.t_new), v0 = V(a.t);
    double xn, dxn, dqn;
    tc::LedgerStep s;
    s.order = a.order, s.dt = dt;
    if (rc) {  // R (al dx' - be dx)/dt + (x + dx')/C = V   with X = C
      dxn = (v1 - x / X + R * be * dx / dt) / (R * al / dt + 1 / X);
      xn = x + dxn;
      dqn = dxn;
      const double rate = (al * dxn - be * dx) / dt;
      s.work_end = {v1 * dqn}, s.work_start = {v0 * dqn};
      s.potential = xn * xn / (2 * X);
      s.power = {R * rate * rate};
      s.numerical_dissipation = dxn * dxn / (2 * X);
      s.source_rate = v1 * rate, s.storage_rate = xn / X * rate;
    } else {  // X (al dI' - be dI)/dt + R (I + dI') = V   with X = L; then q from (al dq' - be dq)/dt = I'
      dxn = (v1 - R * x + X * be * dx / dt) / (X * al / dt + R);
      xn = x + dxn;
      dqn = (dt * xn + be * dq) / al;
      const double rate = (al * dxn - be * dx) / dt, qrate = (al * dqn - be * dq) / dt;
      s.work_end = {v1 * dqn}, s.work_start = {v0 * dqn};
      s.potential = 0.5 * X * xn * xn;
      s.power = {R * xn * xn};
      s.numerical_dissipation = 0.5 * X * dxn * dxn;
      s.source_rate = v1 * qrate, s.storage_rate = X * xn * rate;
    }
    L.step(s);
    x = xn, dx = dxn, q += dqn, dq = dqn;
    c.accept(0.0);
  }
  return {L.work(), L.dissipation(0), L.potential_change(), L.energy_defect_fraction(), L.balance_residual(),
          L.energy_defect(), L.numerical_dissipation()};
}
static void test_ledger_circuits() {
  const double T = 2.0, R = 1.5, w = 2.0, V0 = 3.0;
  auto V = [&](double t) { return 0.5 * V0 * (1 - std::cos(w * t)); };
  for (int rc = 1; rc >= 0; --rc) {
    const double X = rc ? 0.4 : 0.6;               // C (R-C) or L (R-L)
    const double a = rc ? 1 / (R * X) : R / X;     // decay rate
    const double g = rc ? 1 / R : 1 / X;           // x' + a x = g V
    // exact x(t) = (g V0 / 2) [ (1 - e^{-at})/a - (a cos wt + w sin wt - a e^{-at})/(a^2 + w^2) ]
    auto xs = [&](double t) {
      return 0.5 * g * V0 * ((1 - std::exp(-a * t)) / a - (a * std::cos(w * t) + w * std::sin(w * t) - a * std::exp(-a * t)) / (a * a + w * w));
    };
    auto dxs = [&](double t) { return g * V(t) - a * xs(t); };
    const double cur_is_rate = rc;  // current = x' (R-C) or x (R-L)
    auto I = [&](double t) { return cur_is_rate ? dxs(t) : xs(t); };
    const double W = gauss([&](double t) { return V(t) * I(t); }, 0, T);
    const double Q = gauss([&](double t) { return R * I(t) * I(t); }, 0, T);
    const double G = rc ? xs(T) * xs(T) / (2 * X) : 0.5 * X * xs(T) * xs(T);
    const std::string name = rc ? "R-C" : "R-L";
    check(std::fabs(W - G - Q) <= 1e-13 * W, name + ": the exact energies balance (reference check)");
    for (int order = 1; order <= 2; ++order) {
      double eq[3], ew[3], ed[3];
      for (int lvl = 0; lvl < 3; ++lvl) {
        const int n = 100 << lvl;
        const CircuitRun r = run_circuit(rc, order, n, T, R, X, V);
        eq[lvl] = std::fabs(r.joule - Q) / W, ew[lvl] = std::fabs(r.work - W) / W, ed[lvl] = std::fabs(r.defect_fraction);
        // round-off: the change of potential is a difference of states, so its error is about eps G / (largest term
        // of a step), G / (dt P) < 1e3 here: a bound of 1e-10; a missing term of the identity is of order dt or 1
        check(r.residual <= 1e-10, name + " order " + std::to_string(order) + ": balance_residual at round-off: " + str(r.residual));
        if (order == 1)
          check(std::fabs(r.energy_defect - r.numerical) <= 1e-12 * W,
                name + ": Euler defect equals the numerical dissipation: " + str(r.energy_defect) + " vs " + str(r.numerical));
      }
      const double lo = order == 1 ? 0.9 : 1.85, hi = order == 1 ? 1.1 : 2.15;
      auto ok = [&](const double* e) {
        const double p1 = std::log2(e[0] / e[1]), p2 = std::log2(e[1] / e[2]);
        return p1 > lo && p1 < hi && p2 > lo && p2 < hi;
      };
      const std::string tag = name + " order " + std::to_string(order);
      check(ok(eq), tag + ": dissipated energy converges at the integrator's order: " + str(eq[0]) + " " + str(eq[1]) + " " + str(eq[2]));
      check(ok(ew), tag + ": source work converges at the integrator's order: " + str(ew[0]) + " " + str(ew[1]) + " " + str(ew[2]));
      check(ok(ed), tag + ": energy defect converges at the integrator's order: " + str(ed[0]) + " " + str(ed[1]) + " " + str(ed[2]));
      // at 400 steps the errors are below fixed bounds (measured values times 1.25, see the specification)
      // measured with an independent implementation: R-C 1.27e-3 (order 1), 6.6e-6 (order 2); R-L 2.27e-3, 1.28e-5
      const double qb = rc ? (order == 1 ? 1.6e-3 : 8.3e-6) : (order == 1 ? 2.9e-3 : 1.6e-5);
      check(eq[2] < qb, tag + ": dissipated-energy error " + str(eq[2]) + " below " + str(qb));
    }
  }
}

// ------------------------------------------------------------------ 8. zip and .npy reader (independent of the writer)
static std::uint32_t crc_bitwise(const std::string& s) {
  std::uint32_t c = 0xFFFFFFFFu;
  for (unsigned char b : s) {
    c ^= b;
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
  }
  return ~c;
}
static std::uint32_t le(const std::string& s, std::size_t at, int n) {
  std::uint32_t v = 0;
  for (int i = n - 1; i >= 0; --i) v = (v << 8) | static_cast<unsigned char>(s.at(at + i));
  return v;
}
struct ZipMember {
  std::string name, data;
};
static bool read_zip(const std::string& z, std::vector<ZipMember>& out, std::string& why) {
  out.clear();
  if (z.size() < 22) return why = "too short", false;
  const std::size_t e = z.size() - 22;
  if (le(z, e, 4) != 0x06054b50u) return why = "no end record (or a comment)", false;
  const std::uint32_t n = le(z, e + 8, 2), n2 = le(z, e + 10, 2), cds = le(z, e + 12, 4), cdo = le(z, e + 16, 4);
  if (le(z, e + 4, 2) != 0 || le(z, e + 6, 2) != 0 || n != n2 || le(z, e + 20, 2) != 0) return why = "end record fields", false;
  if (std::size_t(cdo) + cds != e) return why = "central directory does not end at the end record", false;
  std::size_t p = cdo, expect_local = 0;
  for (std::uint32_t i = 0; i < n; ++i) {
    if (le(z, p, 4) != 0x02014b50u) return why = "central header signature", false;
    const std::uint32_t made = le(z, p + 4, 2), need = le(z, p + 6, 2), flags = le(z, p + 8, 2), method = le(z, p + 10, 2);
    const std::uint32_t time = le(z, p + 12, 2), date = le(z, p + 14, 2), crc = le(z, p + 16, 4), cs = le(z, p + 20, 4),
                        us = le(z, p + 24, 4), nl = le(z, p + 28, 2), xl = le(z, p + 30, 2), cl = le(z, p + 32, 2),
                        disk = le(z, p + 34, 2), ia = le(z, p + 36, 2), ea = le(z, p + 38, 4), lo = le(z, p + 42, 4);
    if (made != 20 || need != 20 || flags != 0 || method != 0 || time != 0 || date != 0x21 || cs != us || xl || cl || disk ||
        ia || ea)
      return why = "central header fields of member " + std::to_string(i), false;
    const std::string name = z.substr(p + 46, nl);
    if (lo != expect_local) return why = "members are not contiguous from offset 0", false;
    // local header
    if (le(z, lo, 4) != 0x04034b50u || le(z, lo + 4, 2) != 20 || le(z, lo + 6, 2) != 0 || le(z, lo + 8, 2) != 0 ||
        le(z, lo + 10, 2) != 0 || le(z, lo + 12, 2) != 0x21 || le(z, lo + 14, 4) != crc || le(z, lo + 18, 4) != cs ||
        le(z, lo + 22, 4) != us || le(z, lo + 26, 2) != nl || le(z, lo + 28, 2) != 0 || z.substr(lo + 30, nl) != name)
      return why = "local header of " + name, false;
    const std::string data = z.substr(lo + 30 + nl, us);
    if (data.size() != us) return why = "truncated data of " + name, false;
    if (crc_bitwise(data) != crc) return why = "CRC-32 of " + name, false;
    out.push_back({name, data});
    expect_local = lo + 30 + nl + us;
    p += 46 + nl;
  }
  if (expect_local != cdo) return why = "bytes between the last member and the central directory", false;
  if (p != e) return why = "central directory size", false;
  return true;
}
static std::string npy_header(const std::string& descr, const std::vector<std::size_t>& shape) {
  std::string s = "(";
  for (std::size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
  if (shape.size() == 1) s += ",";
  s += ")";
  std::string d = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + s + ", }";
  while ((10 + d.size() + 1) % 64) d += ' ';
  d += '\n';
  std::string h = "\x93NUMPY";
  h += '\x01';
  h += '\x00';
  h += static_cast<char>(d.size() & 0xFF);
  h += static_cast<char>(d.size() >> 8);
  return h + d;
}
static std::vector<double> npy_doubles(const std::string& npy, std::size_t header) {
  if (npy.size() < header) return {};
  std::vector<double> v((npy.size() - header) / 8);
  for (std::size_t i = 0; i < v.size(); ++i) {
    std::uint64_t b = 0;
    for (int k = 7; k >= 0; --k) b = (b << 8) | static_cast<unsigned char>(npy[header + 8 * i + k]);
    std::memcpy(&v[i], &b, 8);
  }
  return v;
}
static std::string slurp(const std::string& f) {
  std::ifstream in(f, std::ios::binary);
  std::ostringstream s;
  s << in.rdbuf();
  return s.str();
}
static bool same_bits(double a, double b) {
  std::uint64_t x, y;
  std::memcpy(&x, &a, 8);
  std::memcpy(&y, &b, 8);
  return x == y;
}

// The members that the NumPy check reads back (its expected values follow the same definitions).
static std::vector<tc::NpyMember> fixture_members() {
  std::vector<tc::NpyMember> m;
  std::vector<double> ramp(1000);
  for (int i = 0; i < 1000; ++i) ramp[i] = i / 7.0;
  m.push_back(tc::NpyMember::doubles("f8_ramp", ramp));
  m.push_back(tc::NpyMember::doubles("f8_special", {0.0, -0.0, kInf, -kInf, kNaN, 5e-324, 1.7976931348623157e308,
                                                     -2.2250738585072014e-308, 1.0 / 3.0}));
  m.push_back(tc::NpyMember::ints("i8_values", {0, 1, -1, std::numeric_limits<std::int64_t>::max(),
                                                 std::numeric_limits<std::int64_t>::min(), 1234567890123LL}));
  tc::NpyMember mat;
  mat.name = "matrix";
  mat.shape = {3, 4};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 4; ++c) mat.f8.push_back(10.0 * r + c);
  m.push_back(mat);
  tc::NpyMember sc;
  sc.name = "scalar";
  sc.shape = {};
  sc.f8 = {2.5};
  m.push_back(sc);
  m.push_back(tc::NpyMember::doubles("empty", {}));
  std::vector<double> big(20000);
  for (int i = 0; i < 20000; ++i) big[i] = 0.5 * i;
  m.push_back(tc::NpyMember::doubles("big", big));
  m.push_back(tc::NpyMember::doubles("circuits.supply.current_A", {1.0, 2.0, 3.0}));
  for (int k = 0; k < 70; ++k) {
    char nm[16];
    std::snprintf(nm, sizeof nm, "m%03d", k);
    m.push_back(tc::NpyMember::doubles(nm, {double(k)}));
  }
  return m;
}
static tc::Series fixture_series() {
  tc::Series s;
  s.column("circuits.supply.current_A", "A");
  s.column("regions.core.joule_J", "J");
  for (int i = 0; i < 50; ++i) s.row({i / 8.0, i / 3.0, i * i / 9.0}, i % 10 == 0);
  return s;
}

static void test_npz(const std::string& dir) {
  // CRC-32 (IEEE): the check value of "123456789"
  check(tc::crc32("123456789", 9) == 0xCBF43926u, "crc32 check value");
  check(tc::crc32("", 0) == 0u && tc::crc32("6789", 4, tc::crc32("12345", 5)) == 0xCBF43926u, "crc32 empty and chained");
  // .npy members: exact header (descr, fortran_order, shape, padding to 64 bytes), little-endian data
  struct H {
    std::vector<std::size_t> shape;
    std::size_t n;
  };
  for (const H& h : {H{{}, 1}, H{{3}, 3}, H{{0}, 0}, H{{2, 3}, 6}, H{{2, 1, 2}, 4}, H{{123456789}, 0}}) {
    if (h.shape.size() == 1 && h.shape[0] == 123456789) continue;
    tc::NpyMember a;
    a.name = "a";
    a.shape = h.shape;
    for (std::size_t i = 0; i < h.n; ++i) a.f8.push_back(1.5 * i - 2);
    const std::string b = tc::npy_bytes(a), want = npy_header("<f8", h.shape);
    check(b.size() == want.size() + 8 * h.n && b.compare(0, want.size(), want) == 0 && want.size() % 64 == 0,
          "npy header for shape of rank " + std::to_string(h.shape.size()));
    const std::vector<double> v = npy_doubles(b, want.size());
    bool ok = v.size() == h.n;
    for (std::size_t i = 0; ok && i < h.n; ++i) ok = v[i] == a.f8[i];
    check(ok, "npy data little-endian doubles");
  }
  {
    const tc::NpyMember iv = tc::NpyMember::ints("i", {-2, 3});
    const std::string b = tc::npy_bytes(iv), want = npy_header("<i8", {2});
    check(b.compare(0, want.size(), want) == 0 && b.size() == want.size() + 16 &&
              static_cast<unsigned char>(b[want.size()]) == 0xFE && static_cast<unsigned char>(b[want.size() + 7]) == 0xFF &&
              static_cast<unsigned char>(b[want.size() + 8]) == 3,
          "npy int64 member: header and little-endian two's complement");
    tc::NpyMember bad = tc::NpyMember::doubles("b", {1, 2, 3});
    bad.shape = {2, 2};
    check(throws<std::invalid_argument>([&] { tc::npy_bytes(bad); }), "npy shape not matching the data throws");
  }
  // the zip file: read back with the reader above, member by member
  const std::vector<tc::NpyMember> mem = fixture_members();
  const std::string f1 = dir + "/tc_members.npz", f2 = dir + "/tc_members_again.npz";
  tc::write_npz(f1, mem);
  tc::write_npz(f2, mem);
  const std::string z = slurp(f1);
  check(z == slurp(f2), "write_npz is deterministic (no time stamps)");
  std::vector<ZipMember> got;
  std::string why;
  const bool ok = read_zip(z, got, why);
  check(ok, "write_npz output parses as a stored zip: " + why);
  if (ok) {
    check(got.size() == mem.size(), "one zip member per array");
    for (std::size_t i = 0; i < got.size() && i < mem.size(); ++i) {
      check(got[i].name == mem[i].name + ".npy", "member name " + got[i].name);
      check(got[i].data == tc::npy_bytes(mem[i]), "member " + got[i].name + " holds the .npy bytes");
    }
    const std::string h = npy_header("<f8", {1000});
    const std::vector<double> ramp = npy_doubles(got[0].data, h.size());
    bool rok = got[0].data.compare(0, h.size(), h) == 0 && ramp.size() == 1000;
    for (int i = 0; rok && i < 1000; ++i) rok = ramp[i] == i / 7.0;
    check(rok, "f8_ramp read back bitwise");
    const std::string hs = npy_header("<f8", {9});
    const std::vector<double> sp = npy_doubles(got[1].data, hs.size());
    check(sp.size() == 9 && same_bits(sp[1], -0.0) && std::isnan(sp[4]) && sp[5] == 5e-324 && sp[2] == kInf,
          "special values read back bitwise");
  }
  // misuse
  check(throws<std::invalid_argument>([&] {
          tc::write_npz(dir + "/tc_bad.npz", {tc::NpyMember::doubles("x", {1}), tc::NpyMember::doubles("x", {2})});
        }),
        "duplicate member names throw");
  check(throws<std::invalid_argument>([&] { tc::write_npz(dir + "/tc_bad.npz", {tc::NpyMember::doubles("a/b", {1})}); }),
        "a '/' in a member name throws");
  check(throws<std::invalid_argument>([&] { tc::write_npz(dir + "/tc_bad.npz", {tc::NpyMember::doubles("", {1})}); }),
        "an empty member name throws");
  check(throws<std::runtime_error>([&] { tc::write_npz(dir + "/no/such/dir/x.npz", {tc::NpyMember::doubles("a", {1})}); }),
        "an unwritable path throws std::runtime_error");
  // member names: printable ASCII without '/' and '\' (the archive carries no UTF-8 flag); at most 65535 bytes with
  // ".npy" (the zip's 16-bit name field); shapes whose element count overflows are refused
  check(throws<std::invalid_argument>([&] { tc::write_npz(dir + "/tc_bad.npz", {tc::NpyMember::doubles("B_\xC2\xB5T", {1})}); }),
        "a non-ASCII member name throws");
  check(throws<std::invalid_argument>([&] { tc::write_npz(dir + "/tc_bad.npz", {tc::NpyMember::doubles("a\tb", {1})}); }),
        "a control character in a member name throws");
  check(throws<std::invalid_argument>([&] { tc::write_npz(dir + "/tc_bad.npz", {tc::NpyMember::doubles("a\\b", {1})}); }),
        "a backslash in a member name throws");
  {
    const std::string longest(65531, 'x'), fl = dir + "/tc_long.npz";
    tc::write_npz(fl, {tc::NpyMember::doubles(longest, {1.0})});
    std::vector<ZipMember> e;
    check(read_zip(slurp(fl), e, why) && e.size() == 1 && e[0].name == longest + ".npy",
          "a member name of 65531 bytes (65535 with .npy) is written: " + why);
    std::remove(fl.c_str());
    check(throws<std::length_error>([&] { tc::write_npz(fl, {tc::NpyMember::doubles(longest + "x", {1.0})}); }),
          "a member name of 65532 bytes throws std::length_error");
    tc::NpyMember huge;
    huge.name = "huge";
    huge.shape = {std::numeric_limits<std::size_t>::max() / 2 + 1, 2};
    check(throws<std::invalid_argument>([&] { tc::npy_bytes(huge); }) &&
              throws<std::invalid_argument>([&] { tc::write_npz(dir + "/tc_bad.npz", {huge}); }),
          "a shape whose element count overflows throws (it would wrap to 0)");
    check(!fs::exists(dir + "/tc_bad.npz") && !fs::exists(fl), "a refused archive leaves no file");
  }
  // the writer writes a temporary file beside the target and renames it: nothing else is left in the directory, an
  // existing archive is replaced, a failure leaves the old archive untouched, and an error at close() is reported
  {
    const fs::path d = fs::path(dir) / "tc_npz_dir";
    fs::remove_all(d);
    fs::create_directories(d);
    auto listing = [&] {
      std::vector<std::string> n;
      for (const auto& e : fs::directory_iterator(d)) n.push_back(e.path().filename().string());
      std::sort(n.begin(), n.end());
      return n;
    };
    auto members_of = [&](const fs::path& f) {
      std::vector<ZipMember> e;
      std::string w;
      std::vector<std::string> n;
      if (read_zip(slurp(f.string()), e, w))
        for (const ZipMember& m : e) n.push_back(m.name);
      return n;
    };
    const fs::path f = d / "a.npz";
    tc::write_npz(f.string(), {tc::NpyMember::doubles("x", {1, 2})});
    tc::write_npz(f.string(), {tc::NpyMember::doubles("y", {3})});
    check(listing() == std::vector<std::string>{"a.npz"} && members_of(f) == std::vector<std::string>{"y.npy"},
          "write_npz replaces an existing archive and leaves no temporary file");
    check(throws<std::invalid_argument>([&] { tc::write_npz((d / "b.npz").string(), {tc::NpyMember::doubles("", {1})}); }) &&
              listing() == std::vector<std::string>{"a.npz"},
          "a refused archive leaves nothing in the directory");
#if defined(__unix__)
    // a read-only directory with a writable archive in it: writing in place would succeed, the temporary file cannot
    // be created, so the call fails and the old archive stays (skipped when the permissions are not enforced)
    fs::permissions(d, fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace);
    const bool enforced = !std::ofstream((d / "probe").string()).good();
    if (enforced) {
      check(throws<std::runtime_error>([&] { tc::write_npz(f.string(), {tc::NpyMember::doubles("z", {4})}); }),
            "write_npz into a read-only directory throws std::runtime_error (it does not write the archive in place)");
      check(members_of(f) == std::vector<std::string>{"y.npy"}, "the old archive is untouched after a failed write");
    }
    fs::permissions(d, fs::perms::owner_all, fs::perm_options::replace);
    if (!enforced) {
      fs::remove(d / "probe");
      std::puts("note: directory permissions are not enforced here; the in-place check was skipped");
    }
    // a file-size limit of 100 bytes: the archive (about 300 bytes) is still in the stream's buffer after write(), so
    // the error appears only when the file is flushed and closed. Some file systems (Lustre) do not enforce the limit
    // for buffered writes, so the case runs in the system's temporary directory, after a probe file of 300 bytes has
    // shown that the limit is enforced there (skipped otherwise)
    const fs::path td = fs::temp_directory_path() / ("tc_npz_fsize_" + std::to_string(static_cast<long>(::getpid())));
    fs::remove_all(td);
    fs::create_directories(td);
    struct rlimit old;
    getrlimit(RLIMIT_FSIZE, &old);
    struct rlimit lim = old;
    lim.rlim_cur = 100;
    void (*prev)(int) = std::signal(SIGXFSZ, SIG_IGN);
    setrlimit(RLIMIT_FSIZE, &lim);
    bool limit_enforced = false;
    {
      std::ofstream probe((td / "probe").string(), std::ios::binary);
      const std::string bytes(300, 'x');
      probe.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      probe.close();
      limit_enforced = !probe;
    }
    bool threw = false;
    if (limit_enforced) {
      threw = throws<std::runtime_error>([&] {
        tc::write_npz((td / "c.npz").string(), {tc::NpyMember::doubles("w", {1, 2, 3, 4, 5, 6, 7, 8})});
      });
    }
    setrlimit(RLIMIT_FSIZE, &old);
    std::signal(SIGXFSZ, prev);
    fs::remove(td / "probe");
    if (limit_enforced) {
      check(threw, "a write error at close() throws std::runtime_error");
      check(fs::is_empty(td), "a failed write leaves neither the archive nor a temporary file");
    } else {
      std::printf("note: the file-size limit is not enforced in %s; the close() check was skipped\n", td.string().c_str());
    }
    fs::remove_all(td);
#endif
    fs::remove_all(d);
  }
  {
    const std::string fe = dir + "/tc_empty.npz";
    tc::write_npz(fe, {});
    std::vector<ZipMember> e;
    check(read_zip(slurp(fe), e, why) && e.empty(), "an empty archive is a valid zip");
  }
}

// ------------------------------------------------------------------ 9. series table
static void test_series(const std::string& dir) {
  {
    tc::Series s;
    check(s.columns() == 1 && s.path(0) == "t_s" && s.unit(0) == "s", "column 0 is the time, unit s");
    check(s.column("circuits.supply.current_A", "A") == 1 && s.column("circuits.supply.flux_linkage_Wb", "Wb") == 2,
          "column() returns the index");
    for (const char* bad : {"", ".a", "a.", "a..b", "a/b", "a\\b", "B_\xC2\xB5T", "a\nb", "circuits.supply.current_A",
                            "circuits.supply", "circuits.supply.current_A.x", "t_s"})
      check(throws<std::invalid_argument>([&] { s.column(bad, "x"); }), std::string("bad or conflicting path '") + bad + "'");
    check(s.find("circuits.supply.flux_linkage_Wb") == 2 && s.find("nope") == tc::Series::npos, "find()");
    check(throws<std::invalid_argument>([&] { s.row({1.0, 2.0}); }), "row of the wrong size throws");
    s.row({0.0, 1.0, 2.0});
    check(throws<std::logic_error>([&] { s.column("late", "x"); }), "column after a row throws");
    tc::Series u("time_s");
    check(u.path(0) == "time_s" && u.unit(0) == "s", "time column name");
  }
  // decimation: 3001 rows, keep flags at 500, 1234, 2999; at most 2000 rows: forced {0, 500, 1234, 2999, 3000} (5),
  // k = ceil(3001 / (2000 - 5)) = 2: the even rows and 2999
  {
    tc::Series s;
    const std::size_t cum = s.column("regions.core.joule_J", "J");
    const std::size_t x = s.column("probes.p1.Bz_T", "T");
    double acc = 0;
    for (int i = 0; i <= 3000; ++i) {
      acc += 0.001 * i;
      const double b = i == 1777 ? -9.0 : (i == 2001 ? 9.0 : std::sin(0.01 * i));  // |peak| 9 first at an odd row
      s.row({0.01 * i, acc, b}, i == 500 || i == 1234 || i == 2999);
    }
    check(s.rows() == 3001 && s.kept(500) && !s.kept(501), "rows and keep flags");
    check(s.decimation(2000) == 2 && s.decimation(5000) == 1, "decimation factor k = ceil(N / (M - forced))");
    std::vector<std::size_t> want;
    for (std::size_t r = 0; r <= 3000; ++r)
      if (r % 2 == 0 || r == 2999) want.push_back(r);
    const std::vector<std::size_t> rows = s.decimated_rows(2000);
    check(rows == want, "decimated rows: every k-th, the forced rows, the last row");
    check(s.decimated_rows(5000).size() == 3001, "no decimation below the cap");
    const nlohmann::json j = s.values_json(2000);
    check(j["regions"]["core"]["joule_J"].size() == want.size() && j["t_s"].size() == want.size(),
          "values_json: nested by path, decimated rows");
    check(j["regions"]["core"]["joule_J"].back().get<double>() == acc, "cumulative channel exact at the last row");
    check(j["t_s"][1].get<double>() == 0.02, "second kept row is row 2");
    const tc::Series::Peak p = s.peak(x);
    check(p.value == -9.0 && p.row == 1777 && p.t == 0.01 * 1777, "peak: largest magnitude, first on ties, from all rows");
    const nlohmann::json pk = s.peaks_json();
    check(pk["probes"]["p1"]["Bz_T"]["value"].get<double>() == -9.0 && pk["probes"]["p1"]["Bz_T"]["t_s"].get<double>() == 0.01 * 1777 &&
              !pk.contains("t_s"),
          "peaks_json nested, without the time column");
    const nlohmann::json un = s.units_json();
    check(un["regions"]["core"]["joule_J"] == "J" && un["t_s"] == "s", "units_json nested by path");
    (void)cum;
  }
  // the decimation factor k = ceil(N / max(1, M - |F|)) around its steps: N = 3997, M = 2000, |F| = 2 gives 3
  // (ceil(3997/1999) would give 2); a brute sweep at M = 10 compares the factor and the rows with the rule
  {
    struct D {
      std::size_t n, m;
      int every;  // keep the rows r % every == 3 (0: none)
      std::size_t k;
    };
    for (const D& d : {D{3997, 2000, 0, 3}, D{3996, 2000, 0, 2}, D{2001, 2000, 0, 2}, D{2000, 2000, 0, 1},
                       D{5995, 2000, 0, 4}, D{11, 10, 4, 2}, D{60, 10, 0, 8}}) {
      tc::Series s;
      for (std::size_t r = 0; r < d.n; ++r) s.row({double(r)}, d.every > 0 && int(r % d.every) == 3);
      check(s.decimation(d.m) == d.k, "decimation of " + std::to_string(d.n) + " rows at " + std::to_string(d.m) + ": k " +
                                          std::to_string(s.decimation(d.m)) + ", expected " + std::to_string(d.k));
    }
    int bad = 0;
    for (std::size_t n = 2; n <= 80; ++n)
      for (int every : {0, 7, 3}) {
        tc::Series s;
        std::vector<bool> keep(n);
        for (std::size_t r = 0; r < n; ++r) {
          keep[r] = every > 0 && int(r % every) == 1;
          s.row({double(r)}, keep[r]);
        }
        const std::size_t M = 10;
        std::size_t f = 0;
        for (std::size_t r = 0; r < n; ++r) f += (r == 0 || r + 1 == n || keep[r]);
        const std::size_t k = n <= M ? 1 : (n + std::max<std::size_t>(1, M > f ? M - f : 1) - 1) / std::max<std::size_t>(1, M > f ? M - f : 1);
        std::vector<std::size_t> want;
        for (std::size_t r = 0; r < n; ++r)
          if (r % k == 0 || r + 1 == n || keep[r]) want.push_back(r);
        if (s.decimation(M) != k || s.decimated_rows(M) != want || (f <= M - 1 && want.size() > M)) ++bad;
      }
    check(bad == 0, "decimation factor and rows on a sweep of N = 2..80 at M = 10 (" + std::to_string(bad) + " wrong)");
  }
  // forced rows above the cap: all of them are kept
  {
    tc::Series s;
    s.column("a", "x");
    for (int i = 0; i < 100; ++i) s.row({double(i), double(i)}, i % 5 == 0);
    const std::vector<std::size_t> r = s.decimated_rows(10);
    std::vector<std::size_t> want;
    for (std::size_t i = 0; i < 100; ++i)
      if (i % 5 == 0 || i == 99) want.push_back(i);
    check(s.decimation(10) == 100 && r == want, "forced rows beyond the cap: only the forced rows and the last");
    check(throws<std::invalid_argument>([&] { s.decimated_rows(1); }), "max_rows below 2 throws");
  }
  // non-finite values: null in JSON, ignored by peaks; a column with no finite value has a null peak
  {
    tc::Series s;
    s.column("v", "x");
    s.column("w", "x");
    s.row({0.0, kNaN, kNaN});
    s.row({1.0, -kInf, kNaN});
    s.row({2.0, 3.0, kNaN});
    const nlohmann::json j = s.values_json(2000);
    check(j["v"][0].is_null() && j["v"][1].is_null() && j["v"][2].get<double>() == 3.0, "non-finite values are null in JSON");
    check(s.peaks_json()["w"].is_null() && s.peak(2).row == tc::Series::npos, "a column without a finite value has a null peak");
  }
  // the npz of a series: one member per column, full rows
  {
    const tc::Series s = fixture_series();
    const std::string f = dir + "/tc_series.npz";
    s.write_npz(f);
    std::vector<ZipMember> got;
    std::string why;
    const bool ok = read_zip(slurp(f), got, why);
    check(ok && got.size() == 3, "series npz parses: " + why);
    if (ok && got.size() == 3) {
      check(got[0].name == "t_s.npy" && got[1].name == "circuits.supply.current_A.npy" && got[2].name == "regions.core.joule_J.npy",
            "series npz member names are the column paths");
      const std::string h = npy_header("<f8", {50});
      const std::vector<double> v = npy_doubles(got[1].data, h.size());
      bool vok = got[1].data.compare(0, h.size(), h) == 0 && v.size() == 50;
      for (int i = 0; vok && i < 50; ++i) vok = v[i] == i / 3.0;
      check(vok, "series npz holds all rows");
    }
  }
}

static int write_fixtures(const std::string& dir) {
  try {
    tc::write_npz(dir + "/members.npz", fixture_members());
    tc::write_npz(dir + "/members_again.npz", fixture_members());
    fixture_series().write_npz(dir + "/series.npz");
  } catch (const std::exception& e) {
    std::printf("writing the fixtures failed: %s\n", e.what());
    return 1;
  }
  std::printf("wrote members.npz, members_again.npz, series.npz to %s\n", dir.c_str());
  return 0;
}

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--write-npz") return write_fixtures(argv[2]);
  const std::string dir = ".";
  const std::vector<std::pair<const char*, std::function<void()>>> sections{
      {"BDF coefficients", test_bdf},
      {"estimator and predictor", test_estimator},
      {"waveforms", test_waveforms},
      {"controller scripts", test_controller_scripts},
      {"controller hand sequences", test_controller_hand},
      {"replay", test_replay},
      {"fixed-step ratio restart", test_fixed_ratio_restart},
      {"uniform steps exact", test_uniform_exact},
      {"orders on variable steps", test_decay_orders},
      {"ratio cap", test_ratio_cap_energy},
      {"ratio cap zero stability", test_ratio_cap_zero_stability},
      {"ledger arithmetic", test_ledger_arithmetic},
      {"ledger circuits", test_ledger_circuits},
      {"npz", [&] { test_npz(dir); }},
      {"series", [&] { test_series(dir); }},
  };
  for (const auto& s : sections) {
    try {
      s.second();
    } catch (const std::exception& e) {
      check(false, std::string(s.first) + ": unexpected exception: " + e.what());
    }
  }
  for (const char* f : {"tc_members.npz", "tc_members_again.npz", "tc_empty.npz", "tc_series.npz"}) std::remove(f);
  if (failures) {
    std::printf("%d transient-control checks failed\n", failures);
    return 1;
  }
  std::puts("transient control: BDF coefficients, estimator, predictor, waveforms, controller, replay, orders, ratio cap, "
            "ledger, npz, series: passed");
  return 0;
}
