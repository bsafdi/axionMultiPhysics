// The decisions of the inexact 3D static Newton iteration (cpp/src/newton_inexact.hpp), without the engine:
//
// - the Eisenstat-Walker forcing term (choice 2, gamma 0.9, alpha 2) with the safeguard of Eisenstat and Walker
//   (1996) against a forcing term that falls too fast, and the safeguard against oversolving the last iteration
//   (Kelley 1995, "Iterative Methods for Linear and Nonlinear Equations", section 6.3, eqs. 6.20-6.21), bounded by
//   eta_max and by the fixed (tight) tolerance;
// - the number of decades of a relative tolerance, which makes iteration counts at different tolerances comparable;
// - the lagging rule of the AMS hierarchy: keep it while a Newton step's iteration count per decade stays at or below
//   a multiple of that of the step that built it; integers only, so that every rank decides alike;
// - the descent check of a direction from an inexact solve: accept a negative slope, else tighten the tolerance a
//   hundredfold down to the fixed tolerance, else give up (the line search then refuses the direction).
//
// Every expected value is computed by hand from the stated rules (the arithmetic is written next to each case), so a
// defect of the header changes a checked number. Cases sit on both sides of every branch: the safeguard threshold, the
// oversolving floor, eta_max, the tight floor, the lagging boundary (equal is kept), the normalization by decades,
// the reference count held from the building step, and the end of the tightening ladder.
#include "../src/newton_inexact.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

namespace nw = axmp::newton;

static int failures = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAILED: %s\n", what.c_str());
  }
}
static bool near(double a, double b, double rel = 1e-14) {
  return std::fabs(a - b) <= rel * std::fmax(std::fabs(a), std::fabs(b));
}
static std::string num(double x) {
  char b[64];
  std::snprintf(b, sizeof b, "%.17g", x);
  return b;
}

int main() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // ------------------------------------------------------------------------------------------ forcing terms
  {
    const nw::Forcing f;  // the defaults are part of the interface
    check(f.eta0 == 0.5 && f.eta_max == 0.9 && f.gamma == 0.9 && f.alpha == 2.0 && f.threshold == 0.1 &&
              f.eta_min == 1e-11,
          "forcing defaults: eta0 0.5, eta_max 0.9, gamma 0.9, alpha 2, threshold 0.1, eta_min 1e-11");
    auto ft = [&](int k, double res, double res_prev, double eta_prev, double target) {
      return nw::forcing_term(f, k, res, res_prev, eta_prev, target);
    };
    double e;
    // k = 0: eta0, unless the oversolving floor 0.5 target / res is larger (capped at eta_max)
    e = ft(0, 1.0, nan, nan, 1e-10);
    check(e == 0.5, "k = 0: eta0 (0.5); got " + num(e));
    e = ft(0, 1e-11, nan, nan, 1e-10);  // 0.5e-10 / 1e-11 = 5 -> eta_max
    check(e == 0.9, "k = 0 at a residual below the target: the oversolving floor capped at eta_max; got " + num(e));
    e = ft(0, 2e-10, 1.0, 0.3, 1e-10);  // k = 0 ignores res_prev and eta_prev; floor 0.25 < 0.5
    check(e == 0.5, "k = 0 ignores the previous iteration; got " + num(e));
    // k = 1: eta_A = 0.9 (1e-3/1e-2)^2 = 9e-3; gamma eta_prev^2 = 0.9 * 0.25 = 0.225 > 0.1 -> max(9e-3, 0.225)
    e = ft(1, 1e-3, 1e-2, 0.5, 1e-10);
    check(near(e, 0.225), "safeguard against a fast fall: 0.225; got " + num(e));
    // k = 2: eta_A = 0.9 (1e-6/1e-3)^2 = 9e-7; gamma eta_prev^2 = 0.9 * 0.050625 = 0.0456 <= 0.1 -> 9e-7;
    // oversolving floor 0.5 * 1e-10 / 1e-6 = 5e-5 -> 5e-5
    e = ft(2, 1e-6, 1e-3, 0.225, 1e-10);
    check(near(e, 5e-5), "oversolving floor 0.5 target / res: 5e-5; got " + num(e));
    // the same without a target: 9e-7
    e = ft(2, 1e-6, 1e-3, 0.225, 0.0);
    check(near(e, 9e-7), "no target: the plain EW term 9e-7; got " + num(e));
    // k = 3: eta_A = 0.9 (1e-9/1e-6)^2 = 9e-7 (eta_prev 5e-5: no safeguard); no target -> 9e-7
    e = ft(3, 1e-9, 1e-6, 5e-5, 0.0);
    check(near(e, 9e-7), "quadratic phase: 9e-7; got " + num(e));
    // both sides of the safeguard threshold, ratio 1e-2 (eta_A = 9e-5), floor 0.5e-10/1e-4 = 5e-7:
    // eta_prev 0.34: 0.9 * 0.1156 = 0.10404 > 0.1 -> 0.10404; eta_prev 0.33: 0.9 * 0.1089 = 0.09801 <= 0.1 -> 9e-5
    e = ft(1, 1e-4, 1e-2, 0.34, 1e-10);
    check(near(e, 0.9 * 0.34 * 0.34), "safeguard just above its threshold: 0.10404; got " + num(e));
    e = ft(1, 1e-4, 1e-2, 0.33, 1e-10);
    check(near(e, 9e-5), "safeguard just below its threshold: 9e-5; got " + num(e));
    // no progress: eta_A = 0.9 -> 0.9; the residual rose by 2: eta_A = 3.6 -> eta_max 0.9
    e = ft(4, 1e-5, 1e-5, 1e-3, 1e-10);
    check(near(e, 0.9), "no progress: 0.9; got " + num(e));
    e = ft(4, 2e-5, 1e-5, 1e-3, 1e-10);
    check(e == 0.9, "a residual that rose: capped at eta_max 0.9; got " + num(e));
    // the tight floor: eta_A = 0.9 (1e-20/1e-5)^2 = 9e-31 -> eta_min 1e-11
    e = ft(5, 1e-20, 1e-5, 1e-6, 0.0);
    check(e == 1e-11, "never below the fixed tolerance eta_min; got " + num(e));
    // inputs that are not finite and positive
    check(ft(1, nan, 1e-2, 0.5, 1e-10) == 1e-11, "a residual that is NaN: eta_min");
    check(ft(1, 0.0, 1e-2, 0.5, 1e-10) == 1e-11, "a residual of 0: eta_min");
    check(ft(1, -1e-3, 1e-2, 0.5, 1e-10) == 1e-11, "a negative residual: eta_min");
    check(ft(1, 1e-3, 0.0, 0.5, 1e-10) == 0.5, "a previous residual of 0: as at k = 0 (eta0)");
    check(ft(1, 1e-3, nan, 0.5, 1e-10) == 0.5, "a previous residual that is NaN: as at k = 0 (eta0)");
    check(ft(1, 1e-3, 1e-2, nan, 1e-10) == 0.5, "a previous forcing term that is NaN: as at k = 0 (eta0)");
    check(ft(1, 1e-3, 1e-2, 0.0, 1e-10) == 0.5, "a previous forcing term of 0: as at k = 0 (eta0)");
    e = ft(2, 1e-6, 1e-3, 0.225, nan);
    check(near(e, 9e-7), "a target that is NaN: no oversolving floor (9e-7); got " + num(e));
    e = ft(2, 1e-6, 1e-3, 0.225, -1.0);
    check(near(e, 9e-7), "a negative target: no oversolving floor (9e-7); got " + num(e));
    e = ft(2, 1e-6, 1e-3, 0.225, inf);
    check(near(e, 9e-7), "an infinite target: no oversolving floor (9e-7); got " + num(e));
  }
  {
    // the options are used: alpha = golden ratio, gamma = 1, eta_max = 0.5, eta_min = 1e-8, eta0 = 0.3
    nw::Forcing f;
    f.alpha = (1.0 + std::sqrt(5.0)) / 2.0;
    f.gamma = 1.0;
    f.eta_max = 0.5;
    f.eta_min = 1e-8;
    f.eta0 = 0.3;
    double e = nw::forcing_term(f, 0, 1.0, nan, nan, 0.0);
    check(e == 0.3, "custom eta0 0.3; got " + num(e));
    e = nw::forcing_term(f, 1, 1e-1, 1.0, 0.1, 0.0);  // 0.1^1.618 = 0.0241; 1 * 0.1^1.618 = 0.0241 <= 0.1
    check(near(e, std::pow(0.1, f.alpha)), "custom alpha and gamma: 0.1^1.618; got " + num(e));
    e = nw::forcing_term(f, 1, 1.0, 1.0, 0.1, 0.0);  // eta_A = 1 -> eta_max 0.5
    check(e == 0.5, "custom eta_max 0.5; got " + num(e));
    e = nw::forcing_term(f, 1, 1e-6, 1.0, 1e-3, 0.0);  // 1e-6^1.618 = 2e-10 -> eta_min 1e-8
    check(e == 1e-8, "custom eta_min 1e-8; got " + num(e));
    f.threshold = 1e-3;  // 1 * 0.1^1.618 = 0.0241 > 1e-3: the safeguard now applies
    e = nw::forcing_term(f, 1, 1e-3, 1.0, 0.1, 0.0);  // eta_A = (1e-3)^1.618 = 1.4e-5 -> max(., 0.0241)
    check(near(e, std::pow(0.1, f.alpha)), "custom threshold: the safeguard applies; got " + num(e));
  }

  // ---------------------------------------------------------------------------------------------- decades
  {
    const double tol[] = {0.9, 0.5, 0.1, 0.099, 0.0099, 1e-3, 1e-11, 2e-11, 1e-30, 1e-40, 1.0, 1.5, 0.0, -1.0, nan, inf};
    const int want[] = {1, 1, 1, 2, 3, 3, 11, 11, 30, 30, 1, 1, 30, 30, 30, 30};
    for (size_t i = 0; i < sizeof want / sizeof want[0]; ++i) {
      const int d = nw::decades(tol[i]);
      check(d == want[i], "decades(" + num(tol[i]) + ") = " + std::to_string(want[i]) + "; got " + std::to_string(d));
    }
  }

  // ---------------------------------------------------------------------------------------------- lagging
  {
    nw::LagState s;
    check(!s.built && s.reused_steps == 0, "a fresh state has no hierarchy");
    check(nw::must_rebuild(s, 3.0), "no hierarchy yet: build");
    check(nw::must_rebuild(s, 0.0), "lagging off: build");
    nw::record_step(s, true, 10, 11);  // built at 10 iterations, fixed tolerance (11 decades)
    check(s.built && s.reference_iterations == 10 && s.reference_decades == 11 && s.last_iterations == 10 &&
              s.last_decades == 11 && s.reused_steps == 0,
          "record_step after a build: the reference is the building step's count");
    check(!nw::must_rebuild(s, 3.0), "the building step itself (10 <= 30): keep");
    check(nw::must_rebuild(s, 0.0), "lagging off (factor 0): always build, whatever the counts");
    check(nw::must_rebuild(s, -1.0), "a negative factor is off: always build");
    nw::record_step(s, false, 30, 11);  // 30 * 11 = 330 > 3 * 10 * 11 = 330? no: equal is kept
    check(s.reused_steps == 1 && s.reference_iterations == 10 && s.last_iterations == 30,
          "record_step on a reused hierarchy: the reference stays, the age grows");
    check(!nw::must_rebuild(s, 3.0), "at exactly the multiple (30 = 3 x 10): keep");
    nw::record_step(s, false, 29, 11);
    check(!nw::must_rebuild(s, 3.0), "below the multiple of the building step's count: keep");
    nw::record_step(s, false, 31, 11);  // 341 > 330: rebuild; a reference taken from the last step (29) would keep
    check(s.reused_steps == 3 && nw::must_rebuild(s, 3.0),
          "above the multiple of the BUILDING step's count (31 > 30): rebuild (the reference is not the last step's)");
    nw::record_step(s, true, 12, 11);
    check(s.reference_iterations == 12 && s.reused_steps == 0 && !nw::must_rebuild(s, 3.0),
          "a rebuild resets the reference and the age");
  }
  {
    // the normalization by decades: built at 4 iterations to 0.5 (1 decade); 40 iterations to 1e-8 (8 decades) are
    // 5 per decade against 4: keep at factor 3 (40 * 1 = 40 <= 3 * 4 * 8 = 96). Raw counts would rebuild (40 > 12).
    nw::LagState s;
    nw::record_step(s, true, 4, 1);
    nw::record_step(s, false, 40, 8);
    check(!nw::must_rebuild(s, 3.0), "iterations per decade, not raw counts: 5 per decade against 4 is kept");
    nw::record_step(s, false, 97, 8);  // 97 > 96
    check(nw::must_rebuild(s, 3.0), "97 iterations over 8 decades against 4 over 1 at factor 3: rebuild");
    // and the other way: built at 110 iterations to 1e-11 (10 per decade); a 1-decade solve of 25 iterations is
    // 25 per decade: rebuild at factor 2 (25 * 11 = 275 > 2 * 110 * 1 = 220)
    nw::LagState t;
    nw::record_step(t, true, 110, 11);
    nw::record_step(t, false, 25, 1);
    check(nw::must_rebuild(t, 2.0), "a loose solve with more iterations per decade than the reference: rebuild");
    nw::record_step(t, false, 20, 1);  // 220 > 220? no
    check(!nw::must_rebuild(t, 2.0), "a loose solve at exactly the multiple per decade: keep");
  }
  {
    // a building step that needed no iteration counts as one; a non-integer factor
    nw::LagState s;
    nw::record_step(s, true, 0, 11);
    check(s.reference_iterations == 1, "the reference count is at least 1");
    nw::record_step(s, false, 3, 11);
    check(!nw::must_rebuild(s, 3.0), "3 iterations against a reference of 1 at factor 3: keep");
    nw::record_step(s, false, 4, 11);
    check(nw::must_rebuild(s, 3.0), "4 against 1 at factor 3: rebuild");
    nw::LagState u;
    nw::record_step(u, true, 10, 5);
    nw::record_step(u, false, 15, 5);
    check(!nw::must_rebuild(u, 1.5), "factor 1.5: 15 against 10 is kept");
    nw::record_step(u, false, 16, 5);
    check(nw::must_rebuild(u, 1.5), "factor 1.5: 16 against 10 is rebuilt");
  }

  // ------------------------------------------------------------------------------------------ descent check
  {
    check(std::strcmp(nw::name(nw::Descent::accept), "accept") == 0 &&
              std::strcmp(nw::name(nw::Descent::tighten), "tighten") == 0 &&
              std::strcmp(nw::name(nw::Descent::give_up), "give_up") == 0,
          "names of the descent decisions");
    const double tight = 1e-11;
    nw::DescentDecision d = nw::check_descent(-1.0, 0.1, tight);
    check(d.action == nw::Descent::accept && d.tolerance == 0.1, "a negative slope is accepted at its tolerance");
    d = nw::check_descent(-1e-300, 1e-11, tight);
    check(d.action == nw::Descent::accept, "a tiny negative slope at the tight tolerance is accepted");
    d = nw::check_descent(1.0, 0.1, tight);
    check(d.action == nw::Descent::tighten && near(d.tolerance, 1e-3), "an ascent direction: tighten 0.1 -> 1e-3");
    d = nw::check_descent(0.0, 0.1, tight);
    check(d.action == nw::Descent::tighten && near(d.tolerance, 1e-3), "a zero slope is no descent: tighten");
    d = nw::check_descent(-0.0, 0.1, tight);
    check(d.action == nw::Descent::tighten, "a slope of -0 is no descent: tighten");
    d = nw::check_descent(1.0, 1e-10, tight);
    check(d.action == nw::Descent::tighten && d.tolerance == tight, "tightened, never below the tight tolerance");
    d = nw::check_descent(1.0, tight, tight);
    check(d.action == nw::Descent::give_up && d.tolerance == tight, "at the tight tolerance: give up");
    d = nw::check_descent(1.0, 5e-12, tight);
    check(d.action == nw::Descent::give_up, "below the tight tolerance: give up");
    d = nw::check_descent(nan, 0.1, tight);
    check(d.action == nw::Descent::give_up, "a slope that is NaN: give up (no tolerance mends it)");
    d = nw::check_descent(-inf, 0.1, tight);
    check(d.action == nw::Descent::give_up, "a slope of -inf: give up");
    d = nw::check_descent(1.0, nan, tight);
    check(d.action == nw::Descent::give_up, "a tolerance that is NaN: give up");
    // the ladder ends: from 0.9, a direction that is never descent is tightened 0.9 -> 9e-3 -> 9e-5 -> 9e-7 -> 9e-9
    // -> 9e-11 -> 1e-11 (6 times) and then given up
    double tol = 0.9;
    int n = 0;
    for (;;) {
      d = nw::check_descent(1.0, tol, tight);
      if (d.action != nw::Descent::tighten) break;
      check(d.tolerance < tol, "each tightening lowers the tolerance");
      tol = d.tolerance;
      if (++n > 50) break;
    }
    check(n == 6 && tol == tight && d.action == nw::Descent::give_up,
          "the ladder from 0.9: six tightenings to the tight tolerance, then give up; got " + std::to_string(n));
  }

  if (failures) {
    std::printf("%d inexact-Newton checks failed\n", failures);
    return 1;
  }
  std::puts("inexact Newton: forcing terms, decades, lagging rule, descent check: passed");
  return 0;
}
