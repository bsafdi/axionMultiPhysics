// The backtracking line search of the 3D static Newton iteration (cpp/src/newton_line_search.hpp): an Armijo search
// on the merit functional that never accepts a trial which raises the merit beyond round-off.
//
// Each case is a merit Pi(t) along a search direction with a known answer. The cases "uphill everywhere" and
// "uphill beyond round-off with a falling residual" are ones in which the plain-decrease search with a residual
// fallback and a fixed number of halvings, which keeps its last trial when no trial passes, accepts a step that
// raises the merit; a local copy of that rule (legacy_search below) shows it, so each case is known to separate the
// two rules.
#include "../src/newton_line_search.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace nw = axmp::newton;

static int failures = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAILED: %s\n", what.c_str());
  }
}

// The plain-decrease rule with a residual fallback: trials t = 1, 1/2, ... (12 of them); accept the first with
// Pi(t) <= Pi0 + 1e-12 |Pi0|, or with a residual below res0; when none passes, keep the last trial (t = 2^-11).
struct Legacy {
  double step;
  bool kept_last;
};
static Legacy legacy_search(double Pi0, double res0, const std::function<double(double)>& merit,
                            const std::function<double(double)>& residual) {
  double t = 1.0;
  double tried = 1.0;
  for (int ls = 0; ls < 12; ++ls, t *= 0.5) {
    tried = t;
    if (merit(t) <= Pi0 + 1e-12 * std::fabs(Pi0)) return {t, false};
    if (residual(t) < res0) return {t, false};
  }
  return {tried, true};
}

int main() {
  const double Pi0 = -3.0, slope = -1.0, res0 = 1e-3;
  int nm = 0, nr = 0;
  auto counted = [&](std::function<double(double)> f, int& n) {
    return std::function<double(double)>([f, &n](double t) {
      ++n;
      return f(t);
    });
  };

  {  // 1. exact Newton step on a quadratic: Pi(t) = Pi0 + slope t - slope t^2 / 2 -> t = 1 at once
    nm = nr = 0;
    auto merit = counted([&](double t) { return Pi0 + slope * t - 0.5 * slope * t * t; }, nm);
    auto resid = counted([&](double t) { return res0 * (1 - t); }, nr);
    const nw::LineSearchResult r = nw::armijo(Pi0, slope, res0, 1e-12, merit, resid);
    check(r.step == 1.0 && r.halvings == 0 && r.accepted_by == nw::Accepted::merit, "quadratic: full step");
    check(r.merit == Pi0 + 0.5 * slope, "quadratic: merit at the accepted step");
    check(nm == 1 && nr == 0 && r.merit_evaluations == 1 && r.residual_evaluations == 0,
          "quadratic: one merit evaluation, no residual evaluation");
    check(std::string(nw::name(r.accepted_by)) == "merit", "name of Accepted::merit");
  }
  {  // 2. an overshooting step: Pi(t) = Pi0 - t + 5 t^2; t = 1, 1/2, 1/4 raise the merit, t = 1/8 is the first
     //    that satisfies Pi(t) <= Pi0 + 1e-4 t slope
    nm = nr = 0;
    std::vector<double> trials;
    auto merit = counted([&](double t) {
      trials.push_back(t);
      return Pi0 - t + 5 * t * t;
    }, nm);
    auto resid = counted([&](double) { return 1.0; }, nr);
    const nw::LineSearchResult r = nw::armijo(Pi0, slope, res0, 1e-12, merit, resid);
    check(r.step == 0.125 && r.halvings == 3 && r.accepted_by == nw::Accepted::merit, "overshoot: t = 1/8 after 3 halvings");
    check(trials == std::vector<double>({1.0, 0.5, 0.25, 0.125}), "overshoot: trials are exact powers of 1/2, in order");
    check(nr == 0, "overshoot: the residual is not evaluated when the merit change is above round-off");
    check(r.merit == Pi0 - 0.125 + 5 * 0.125 * 0.125, "overshoot: merit at the accepted step");
  }
  {  // 3. insufficient decrease: Pi(t) = Pi0 + 1e-6 slope t falls, but by less than c1 t slope at every trial. The
     //    plain-decrease rule takes t = 1; Armijo takes no step.
    nm = nr = 0;
    auto merit = counted([&](double t) { return Pi0 + 1e-6 * slope * t; }, nm);
    auto resid = counted([&](double) { return 2 * res0; }, nr);
    const Legacy old = legacy_search(Pi0, res0, merit, resid);
    check(old.step == 1.0 && !old.kept_last, "insufficient decrease: the plain-decrease rule accepts t = 1");
    nm = nr = 0;
    const nw::LineSearchResult r = nw::armijo(Pi0, slope, res0, 0.0, merit, resid);
    check(r.step == 0.0 && r.accepted_by == nw::Accepted::none, "insufficient decrease: Armijo accepts no trial");
    check(r.halvings == 30 && nm == 30, "insufficient decrease: all 30 trials are tried");
    check(r.merit == Pi0, "insufficient decrease: the merit is the starting one");
  }
  {  // 4. uphill everywhere (a merit inconsistent with the slope, as from a defective law): Pi(t) = Pi0 + t, the
     //    residual does not fall. The legacy rule keeps t = 2^-11 although Pi rose; Armijo keeps the iterate.
    auto merit = [&](double t) { return Pi0 + t; };
    auto resid = [&](double t) { return res0 * (1 + t); };
    const Legacy old = legacy_search(Pi0, res0, merit, resid);
    check(old.kept_last && old.step == std::ldexp(1.0, -11) && merit(old.step) > Pi0,
          "uphill: the legacy rule keeps an uphill step (the case separates the rules)");
    const nw::LineSearchResult r = nw::armijo(Pi0, slope, res0, 1e-12, merit, resid);
    check(r.step == 0.0 && r.accepted_by == nw::Accepted::none && r.merit == Pi0, "uphill: Armijo takes no step");
    check(std::string(nw::name(r.accepted_by)) == "none", "name of Accepted::none");
  }
  {  // 5a. merit flat to round-off, residual falling: the residual decides (t = 1)
    nm = nr = 0;
    auto merit = counted([&](double) { return Pi0 + 1e-14; }, nm);
    auto resid = counted([&](double t) { return res0 * (1 - 0.5 * t); }, nr);
    const nw::LineSearchResult r = nw::armijo(Pi0, slope, res0, 1e-12, merit, resid);
    check(r.step == 1.0 && r.accepted_by == nw::Accepted::residual, "round-off: accepted by the residual");
    check(nm == 1 && nr == 1, "round-off: one merit and one residual evaluation");
    check(std::string(nw::name(r.accepted_by)) == "residual", "name of Accepted::residual");
    // flat to round-off but the residual does not fall: rejected; at t = 1/2 the residual falls
    nm = nr = 0;
    auto resid2 = counted([&](double t) { return t > 0.75 ? 2 * res0 : 0.5 * res0; }, nr);
    const nw::LineSearchResult r2 = nw::armijo(Pi0, slope, res0, 1e-12, merit, resid2);
    check(r2.step == 0.5 && r2.halvings == 1 && r2.accepted_by == nw::Accepted::residual,
          "round-off: a trial whose residual does not fall is rejected");
  }
  {  // 5b. the merit rises beyond round-off while the residual falls: the legacy rule accepts the uphill trial
     //     through its residual fallback; Armijo does not
    auto merit = [&](double t) { return Pi0 + 1e-3 * t; };
    auto resid = [&](double t) { return res0 * (1 - 0.5 * t); };
    const Legacy old = legacy_search(Pi0, res0, merit, resid);
    check(!old.kept_last && old.step == 1.0 && merit(old.step) > Pi0,
          "rising merit: the legacy residual fallback accepts an uphill step (the case separates the rules)");
    nr = 0;
    auto rc = counted(resid, nr);
    const nw::LineSearchResult r = nw::armijo(Pi0, slope, res0, 1e-12, merit, rc);
    check(r.step == 0.0 && r.accepted_by == nw::Accepted::none, "rising merit: Armijo takes no step");
    check(nr == 0, "rising merit: the residual is not consulted above round-off");
  }
  {  // 6. a non-finite merit (a law returning NaN or infinity) is never accepted
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    for (double bad : {nan, inf}) {
      auto merit = [&](double) { return bad; };
      auto resid = [&](double) { return 0.0; };
      const nw::LineSearchResult r = nw::armijo(Pi0, slope, res0, 1e-12, merit, resid);
      check(r.step == 0.0 && r.accepted_by == nw::Accepted::none, "non-finite merit: no step");
    }
    // NaN only at the full step: the first finite trial that satisfies Armijo is taken
    auto merit = [&](double t) { return t == 1.0 ? nan : Pi0 + slope * t - 0.5 * slope * t * t; };
    auto resid = [&](double) { return 0.0; };
    const nw::LineSearchResult r = nw::armijo(Pi0, slope, res0, 1e-12, merit, resid);
    check(r.step == 0.5 && r.accepted_by == nw::Accepted::merit, "NaN at t = 1: t = 1/2 accepted");
  }
  {  // 7. the constants: c1 and the number of trials are arguments
    auto merit = [&](double t) { return Pi0 + 0.5 * slope * t; };  // exactly half the linear decrease
    auto resid = [&](double) { return 1.0; };
    check(nw::armijo(Pi0, slope, res0, 0.0, merit, resid, 0.5).step == 1.0, "c1 = 0.5: accepted at the boundary");
    check(nw::armijo(Pi0, slope, res0, 0.0, merit, resid, 0.6).step == 0.0, "c1 = 0.6: rejected");
    auto never = [&](double) { return Pi0 + 1.0; };
    const nw::LineSearchResult r = nw::armijo(Pi0, slope, res0, 0.0, never, resid, 1e-4, 7);
    check(r.halvings == 7 && r.merit_evaluations == 7, "max_trials = 7");
  }
  {  // 8. a direction that is not a descent direction (slope >= 0, or not finite) is never accepted, not even a merit
     //    that rises by less than c1 t slope or stays within round-off
    for (double bad_slope : {1.0, 0.0, std::numeric_limits<double>::quiet_NaN()}) {
      int n = 0;
      auto merit = [&](double t) {
        ++n;
        return Pi0 + 5e-5 * t;
      };
      auto resid = [&](double) { return 0.0; };
      const nw::LineSearchResult r = nw::armijo(Pi0, bad_slope, res0, 1e-3, merit, resid);
      check(r.step == 0.0 && r.accepted_by == nw::Accepted::none && r.merit == Pi0 && n == 0,
            "a slope that is not negative: no trial is accepted or evaluated");
    }
  }
  if (failures) {
    std::printf("%d line-search checks failed\n", failures);
    return 1;
  }
  std::puts("Armijo line search: full step, overshoot, insufficient decrease, uphill, round-off fallback, non-finite: passed");
  return 0;
}
