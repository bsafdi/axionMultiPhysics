// The stage driver of the static Newton solves (cpp/src/newton_continuation.hpp): automatic continuation in the drive
// factor after an iteration cap, explicit schedules, the reasons a solve ends with, and the directional-derivative
// check that is run where a line search collapses.
//
// Each case scripts the outcome of every Newton stage the driver asks for and checks the sequence of stages (their
// factors, the factor each starts from), the final reason and the totals against the rule of the specification:
//   automatic: a stage at factor 1 from the initial guess; a capped first stage whose relative residual is at most
//     progress_residual (1e-4) is extended once from its own iterate; only after "iteration_cap" a continuation from
//     factor 0 with the step d = first_step, the trial factor min(1, accepted + d), after which d is the step tried
//     (f - accepted); a converged trial is accepted and d doubles; a trial at the cap is discarded and d halves;
//     d < min_step ends with "continuation_step_underflow"; any other reason ends the solve with that reason at once
//     (never swallowed, never continued); no (factor, from) pair runs twice;
//   explicit: the given factors in order, each from the previous one (the first from 0); the first stage that does
//     not converge ends the solve with its reason, and no automatic continuation or extension follows.
// The factors of the automatic rule are dyadic, so they are compared exactly.
#include "../src/newton_continuation.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace nw = axmp::newton;
using R = nw::Reason;

static int failures = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAILED: %s\n", what.c_str());
  }
}

// A scripted Newton stage: returns the next outcome of `script` and records (factor, from_factor) and whether the
// call was an extension. A call beyond the script is a failure of the driver (it ran a stage it should not have).
struct Script {
  explicit Script(std::vector<nw::StageOutcome> o = {}) : outcomes(std::move(o)) {}
  std::vector<nw::StageOutcome> outcomes;
  std::vector<std::pair<double, double>> calls;
  std::vector<bool> extensions;
  bool overran = false;
  std::function<nw::StageOutcome(double, double, bool)> fn() {
    return [this](double f, double from, bool ext) {
      calls.push_back({f, from});
      extensions.push_back(ext);
      if (calls.size() > outcomes.size()) {
        overran = true;
        return nw::StageOutcome{R::converged, 0};
      }
      return outcomes[calls.size() - 1];
    };
  }
};

static nw::StageOutcome O(R r, int it) { return nw::StageOutcome{r, it}; }
// a capped stage whose last iterate has the relative residual `rel`
static nw::StageOutcome Cap(int it, double rel) { return nw::StageOutcome{R::iteration_cap, it, rel}; }

static std::string label(const std::string& c, const std::string& what) { return c + ": " + what; }

// The recorded steps agree with the stage calls and outcomes; the totals add up.
static void check_steps(const std::string& c, const nw::ContinuationResult& res, const Script& s) {
  check(!s.overran, label(c, "no stage beyond the script"));
  check(res.steps.size() == s.calls.size(), label(c, "one step per stage call"));
  int sum = 0;
  for (size_t k = 0; k < res.steps.size() && k < s.calls.size(); ++k) {
    check(res.steps[k].factor == s.calls[k].first && res.steps[k].from_factor == s.calls[k].second,
          label(c, "step " + std::to_string(k) + " records the stage's factors"));
    check(res.steps[k].reason == s.outcomes[k].reason && res.steps[k].iterations == s.outcomes[k].iterations,
          label(c, "step " + std::to_string(k) + " records the stage's outcome"));
    check(res.steps[k].extension == s.extensions[k], label(c, "step " + std::to_string(k) + " records the extension"));
    sum += res.steps[k].iterations;
  }
  check(res.iterations == sum, label(c, "iterations = the sum over the stages"));
  double reached = 0.0;
  for (const auto& st : res.steps)
    if (st.reason == R::converged) reached = st.factor;
  check(res.reached_factor == reached, label(c, "reached_factor = the factor of the last converged stage"));
}

static void expect_calls(const std::string& c, const Script& s, const std::vector<std::pair<double, double>>& want) {
  bool same = s.calls.size() == want.size();
  for (size_t k = 0; same && k < want.size(); ++k) same = s.calls[k] == want[k];
  if (!same) {
    std::string got;
    for (auto& p : s.calls) got += " (" + std::to_string(p.first) + " from " + std::to_string(p.second) + ")";
    check(false, label(c, "stage sequence; got" + got));
  }
}

static nw::ContinuationSchedule automatic() { return nw::ContinuationSchedule{}; }

static nw::ContinuationSchedule factors(std::vector<double> f) {
  nw::ContinuationSchedule s;
  s.automatic = false;
  s.factors = std::move(f);
  return s;
}

int main() {
  // ---- names: the strings of static.nonlinear.reason and of the steps' reasons
  check(std::string(nw::name(R::converged)) == "converged", "name converged");
  check(std::string(nw::name(R::line_search_collapsed)) == "line_search_collapsed", "name line_search_collapsed");
  check(std::string(nw::name(R::iteration_cap)) == "iteration_cap", "name iteration_cap");
  check(std::string(nw::name(R::linear_solve_failed)) == "linear_solve_failed", "name linear_solve_failed");
  check(std::string(nw::name(R::law_not_finite)) == "law_not_finite", "name law_not_finite");
  check(std::string(nw::name(R::continuation_step_underflow)) == "continuation_step_underflow",
        "name continuation_step_underflow");

  // ---- defaults of the schedule (the automatic rule's constants)
  {
    const nw::ContinuationSchedule s;
    check(s.automatic && s.factors.empty(), "default schedule: automatic");
    check(s.first_step == 0.5 && s.min_step == 1.0 / 1024, "default first_step 1/2, min_step 2^-10");
    check(s.progress_residual == 1e-4, "default progress_residual 1e-4");
  }

  // ---- 1. automatic: converges at once -> one stage, no continuation
  {
    Script s{{O(R::converged, 5)}};
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps("1", r, s);
    expect_calls("1", s, {{1.0, 0.0}});
    check(r.reason == R::converged && !r.continued && r.reached_factor == 1.0 && r.iterations == 5, "1: result");
  }
  // ---- 2-4. automatic: a reason other than the cap ends the solve at once, without continuation
  for (R first : {R::line_search_collapsed, R::linear_solve_failed, R::law_not_finite}) {
    const std::string c = std::string("2-4 ") + nw::name(first);
    Script s{{O(first, 3)}};
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps(c, r, s);
    expect_calls(c, s, {{1.0, 0.0}});
    check(r.reason == first, label(c, "the stage's reason is the result's"));
    check(!r.continued && r.reached_factor == 0.0, label(c, "no continuation"));
  }
  // ---- 5. the cap at full drive, then continuation that converges at once: 1 (cap), 1/2 from 0, 1 from 1/2
  {
    Script s{{O(R::iteration_cap, 40), O(R::converged, 6), O(R::converged, 4)}};
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps("5", r, s);
    expect_calls("5", s, {{1.0, 0.0}, {0.5, 0.0}, {1.0, 0.5}});
    check(r.reason == R::converged && r.continued && r.reached_factor == 1.0 && r.iterations == 50, "5: result");
  }
  // ---- 6. halving after a capped trial, doubling after an accepted one:
  //      1 (cap); 1/2 from 0 (cap, d -> 1/4); 1/4 from 0 (ok, d -> 1/2); 3/4 from 1/4 (ok, d -> 1); 1 from 3/4 (ok)
  {
    Script s{{O(R::iteration_cap, 40), O(R::iteration_cap, 40), O(R::converged, 5), O(R::converged, 5),
              O(R::converged, 3)}};
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps("6", r, s);
    expect_calls("6", s, {{1.0, 0.0}, {0.5, 0.0}, {0.25, 0.0}, {0.75, 0.25}, {1.0, 0.75}});
    check(r.reason == R::converged && r.continued && r.reached_factor == 1.0, "6: result");
  }
  // ---- 7. a capped trial after accepted ones restarts from the last accepted factor, and the clipped trial's step
  //      is the step tried: 1 (cap); 1/2 (ok, d 1); 1 from 1/2 (clipped: d 1/2; cap, d 1/4); 3/4 from 1/2 (ok, d 1/2);
  //      1 from 3/4. The same stage from the same state never runs twice.
  {
    Script s{{O(R::iteration_cap, 40), O(R::converged, 5), O(R::iteration_cap, 40), O(R::converged, 4),
              O(R::converged, 4)}};
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps("7", r, s);
    expect_calls("7", s, {{1.0, 0.0}, {0.5, 0.0}, {1.0, 0.5}, {0.75, 0.5}, {1.0, 0.75}});
    check(r.reason == R::converged && r.reached_factor == 1.0, "7: result");
  }
  // ---- 8. every stage at the cap: 1, then 1/2, 1/4, ..., 2^-10 from 0, then d = 2^-11 < min_step -> underflow
  {
    Script s;
    for (int k = 0; k <= 10; ++k) s.outcomes.push_back(O(R::iteration_cap, 1));
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps("8", r, s);
    std::vector<std::pair<double, double>> want{{1.0, 0.0}};
    for (int k = 1; k <= 10; ++k) want.push_back({std::ldexp(1.0, -k), 0.0});
    expect_calls("8", s, want);
    check(r.reason == R::continuation_step_underflow, "8: underflow");
    check(r.continued && r.reached_factor == 0.0 && r.iterations == 11, "8: continued, nothing reached");
  }
  // ---- 9. a reason met during continuation is never swallowed: the collapse at 1/2 ends the solve
  {
    Script s{{O(R::iteration_cap, 40), O(R::line_search_collapsed, 2)}};
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps("9", r, s);
    expect_calls("9", s, {{1.0, 0.0}, {0.5, 0.0}});
    check(r.reason == R::line_search_collapsed && r.continued, "9: the collapse is the result");
  }
  // ---- 10. ... also after accepted stages, and for a failed linear solve and a non-finite law value
  for (R late : {R::line_search_collapsed, R::linear_solve_failed, R::law_not_finite}) {
    const std::string c = std::string("10 ") + nw::name(late);
    Script s{{O(R::iteration_cap, 40), O(R::converged, 5), O(late, 1)}};
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps(c, r, s);
    expect_calls(c, s, {{1.0, 0.0}, {0.5, 0.0}, {1.0, 0.5}});
    check(r.reason == late && r.reached_factor == 0.5, label(c, "the late reason is the result"));
  }
  // ---- 11. explicit schedule, all converge: each stage from the previous factor, the first from 0
  {
    Script s{{O(R::converged, 4), O(R::converged, 3), O(R::converged, 2)}};
    const auto r = nw::continuation(factors({0.25, 0.5, 1.0}), s.fn());
    check_steps("11", r, s);
    expect_calls("11", s, {{0.25, 0.0}, {0.5, 0.25}, {1.0, 0.5}});
    check(r.reason == R::converged && !r.continued && r.reached_factor == 1.0 && r.iterations == 9, "11: result");
  }
  // ---- 12. explicit schedule: a stage at the cap ends the solve with iteration_cap (no automatic continuation)
  {
    Script s{{O(R::converged, 4), O(R::iteration_cap, 40)}};
    const auto r = nw::continuation(factors({0.5, 1.0}), s.fn());
    check_steps("12", r, s);
    expect_calls("12", s, {{0.5, 0.0}, {1.0, 0.5}});
    check(r.reason == R::iteration_cap && !r.continued && r.reached_factor == 0.5, "12: result");
  }
  // ---- 13. explicit [1]: the cap is the result (the way to switch continuation off)
  {
    Script s{{O(R::iteration_cap, 1)}};
    const auto r = nw::continuation(factors({1.0}), s.fn());
    check_steps("13", r, s);
    expect_calls("13", s, {{1.0, 0.0}});
    check(r.reason == R::iteration_cap && !r.continued && r.reached_factor == 0.0, "13: result");
  }
  // ---- 14. explicit: a collapse in the first stage ends the solve, later factors are not run
  {
    Script s{{O(R::line_search_collapsed, 1)}};
    const auto r = nw::continuation(factors({0.5, 1.0}), s.fn());
    check_steps("14", r, s);
    expect_calls("14", s, {{0.5, 0.0}});
    check(r.reason == R::line_search_collapsed && !r.continued, "14: result");
  }
  // ---- 15. the constants are honoured: first_step 1/4, min_step 1/8: 1, 1/4, 1/8, then 1/16 < 1/8 -> underflow
  {
    nw::ContinuationSchedule sc;
    sc.first_step = 0.25;
    sc.min_step = 0.125;
    Script s{{O(R::iteration_cap, 2), O(R::iteration_cap, 2), O(R::iteration_cap, 2)}};
    const auto r = nw::continuation(sc, s.fn());
    check_steps("15", r, s);
    expect_calls("15", s, {{1.0, 0.0}, {0.25, 0.0}, {0.125, 0.0}});
    check(r.reason == R::continuation_step_underflow, "15: underflow");
  }
  // ---- 16. the trial factor is capped at 1: accepted 3/4 with d = 3/2 tries 1, not 9/4; when that trial is capped
  //      the next halves the step tried (1/4), not 3/2: 7/8 from 3/4
  {
    nw::ContinuationSchedule sc;
    sc.first_step = 0.75;
    Script s{{O(R::iteration_cap, 2), O(R::converged, 2), O(R::converged, 2)}};
    const auto r = nw::continuation(sc, s.fn());
    check_steps("16", r, s);
    expect_calls("16", s, {{1.0, 0.0}, {0.75, 0.0}, {1.0, 0.75}});
    check(r.reason == R::converged, "16: result");
    Script t{{O(R::iteration_cap, 2), O(R::converged, 2), O(R::iteration_cap, 2), O(R::converged, 2),
              O(R::converged, 2)}};
    const auto r2 = nw::continuation(sc, t.fn());
    check_steps("16b", r2, t);
    expect_calls("16b", t, {{1.0, 0.0}, {0.75, 0.0}, {1.0, 0.75}, {0.875, 0.75}, {1.0, 0.875}});
    check(r2.reason == R::converged, "16b: result");
  }
  // ---- 18. a capped first stage that is still progressing (relative residual <= 1e-4) is extended once from its own
  //      iterate; when the extension converges no continuation runs
  {
    Script s{{Cap(40, 2.2e-7), O(R::converged, 2)}};
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps("18", r, s);
    expect_calls("18", s, {{1.0, 0.0}, {1.0, 0.0}});
    check(s.extensions == std::vector<bool>({false, true}), "18: the second stage is the extension");
    check(r.reason == R::converged && !r.continued && r.reached_factor == 1.0 && r.iterations == 42, "18: result");
  }
  // ---- 19. ... an extension at the cap starts the continuation; the extension's other reason ends the solve
  {
    Script s{{Cap(40, 1e-6), Cap(40, 1e-7), O(R::converged, 5), O(R::converged, 4)}};
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps("19", r, s);
    expect_calls("19", s, {{1.0, 0.0}, {1.0, 0.0}, {0.5, 0.0}, {1.0, 0.5}});
    check(s.extensions == std::vector<bool>({false, true, false, false}), "19: one extension");
    check(r.reason == R::converged && r.continued, "19: result");
    Script t{{Cap(40, 1e-6), O(R::line_search_collapsed, 3)}};
    const auto r2 = nw::continuation(automatic(), t.fn());
    check_steps("19b", r2, t);
    check(r2.reason == R::line_search_collapsed && !r2.continued, "19b: the extension's collapse is the result");
  }
  // ---- 20. not progressing (relative residual above 1e-4, or unknown): no extension; and only the first stage is
  //      ever extended (a progressing capped trial during the continuation halves the step)
  {
    Script s{{Cap(40, 2e-4), O(R::converged, 5), O(R::converged, 4)}};
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps("20", r, s);
    expect_calls("20", s, {{1.0, 0.0}, {0.5, 0.0}, {1.0, 0.5}});
    Script t{{O(R::iteration_cap, 40), Cap(40, 1e-9), O(R::converged, 5), O(R::converged, 3), O(R::converged, 2)}};
    const auto r2 = nw::continuation(automatic(), t.fn());
    check_steps("20b", r2, t);
    expect_calls("20b", t, {{1.0, 0.0}, {0.5, 0.0}, {0.25, 0.0}, {0.75, 0.25}, {1.0, 0.75}});
    check(r2.steps.size() == 5 && t.extensions == std::vector<bool>(5, false), "20b: no extension in continuation");
    (void)r;
  }
  // ---- 20c. progressing is judged on the smallest residual of the last iterates: at a knee the residual is not
  //      monotone, so a last iterate above the threshold with a recent one below it still extends; a recent minimum
  //      above it does not, whatever the last residual; NaN falls back to the last residual
  {
    nw::StageOutcome c = Cap(40, 2e-4);
    c.recent_min_residual = 2e-6;
    Script s{{c, O(R::converged, 2)}};
    const auto r = nw::continuation(automatic(), s.fn());
    check_steps("20c", r, s);
    check(s.extensions == std::vector<bool>({false, true}) && r.reason == R::converged, "20c: extended on the minimum");
    nw::StageOutcome d = Cap(40, 1e-5);
    d.recent_min_residual = 3e-4;   // inconsistent on purpose: the minimum decides
    Script t{{d, O(R::converged, 5), O(R::converged, 4)}};
    const auto r2 = nw::continuation(automatic(), t.fn());
    check_steps("20d", r2, t);
    check(t.extensions == std::vector<bool>(3, false), "20d: the recent minimum above the threshold: no extension");
    const std::vector<double> h = {1e-3, 1e-6, 2e-4, 1e-4, 5e-5};
    check(nw::recent_minimum(h) == 5e-5, "recent_minimum: the last three");
    check(nw::recent_minimum({2e-4, 1e-5}) == 1e-5, "recent_minimum: fewer than three");
    check(std::isnan(nw::recent_minimum({})), "recent_minimum: none");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    check(nw::recent_minimum({1e-3, nan, 2e-3}) == 1e-3, "recent_minimum: a NaN is skipped");
    (void)r;
  }
  // ---- 21. an explicit schedule is never extended
  {
    Script s{{Cap(40, 1e-9)}};
    const auto r = nw::continuation(factors({1.0}), s.fn());
    check_steps("21", r, s);
    expect_calls("21", s, {{1.0, 0.0}});
    check(r.reason == R::iteration_cap, "21: result");
  }

  // ---- 17. directional-derivative check
  {
    // a consistent quadratic merit: Pi(t) = 2 + s t + 3 t^2, slope s; exact at every h, so the largest h is reported
    const double s = -0.7, ro = 1e-12;
    const auto ok = nw::directional_check(s, [&](double t) { return 2.0 + s * t + 3.0 * t * t; }, ro);
    check(ok.passed && ok.conclusive, "17: a consistent merit passes, conclusively");
    check(std::fabs(ok.fd_slope - s) <= 1e-9 && ok.relative_difference <= 1e-9, "17: the central difference");
    check(ok.slope == s && ok.step == 1.0 && ok.roundoff == ro, "17: slope, step 1 and round-off recorded");
    // the merit's negative (a merit inconsistent with the residual): central difference -s, relative difference 2;
    // reported at the smallest step that resolves it
    const auto bad = nw::directional_check(s, [&](double t) { return -(2.0 + s * t + 3.0 * t * t); }, ro);
    check(!bad.passed && bad.conclusive, "17: a merit with the opposite slope fails, conclusively");
    check(std::fabs(bad.relative_difference - 2.0) <= 1e-9 && std::fabs(bad.fd_slope + s) <= 1e-9,
          "17: relative difference 2");
    check(bad.step == 1e-4, "17: reported at the smallest resolving step");
    // a merit off by a factor 1.5 (an energy that does not integrate its H): fails
    const auto scaled =
        nw::directional_check(s, [&](double t) { return 1.5 * (2.0 + s * t + 3.0 * t * t); }, ro);
    check(!scaled.passed && std::fabs(scaled.relative_difference - 1.0 / 3.0) <= 1e-9, "17: factor 1.5 fails");
    // a cubic: the truncation error is 50 h^2; the largest h at which it is within 1e-2 of the slope is 1e-2
    const auto cubic = nw::directional_check(s, [&](double t) { return 1.0 + s * t + 50.0 * t * t * t; }, ro);
    check(cubic.passed && cubic.step == 1e-2, "17: the cubic passes at h = 1e-2");
    // a non-finite merit fails
    const auto nan =
        nw::directional_check(s, [](double) { return std::numeric_limits<double>::quiet_NaN(); }, ro);
    check(!nan.passed && !nan.conclusive, "17: a non-finite merit fails");
    // round-off: a slope far below the merit's round-off, with the merit's noise of that size at +-h (the worst
    // case of a central difference): it agrees within round-off at h = 1, and says that this is not conclusive
    const double tiny = 1e-15, r2 = 1e-12;
    const auto noise = nw::directional_check(
        tiny, [&](double t) { return 5.0 + tiny * t + (t > 0 ? 0.5 : -0.5) * r2; }, r2);
    check(noise.passed && !noise.conclusive && noise.step == 1.0, "17: within round-off, not conclusive");
    // ... the same noise without the round-off scale: no h agrees (the difference is r2 / (2h) against 1e-15)
    const auto blind = nw::directional_check(
        tiny, [&](double t) { return 5.0 + tiny * t + (t > 0 ? 0.5 : -0.5) * r2; }, 0.0);
    check(!blind.passed, "17: without the round-off scale the noise fails the check");
    // a merit inconsistent with its residual (the negated quadratic, fd = -slope) whose slope is only 1e2 or 1e3 times
    // its round-off: resolved at h = 1 (and at 0.1 for 1e3), unresolved below, where the round-off slack lets anything
    // agree; the resolved disagreement decides: failed, conclusively
    for (const double ratio : {1e2, 1e3}) {
      const double sl = -1.0, rr = std::fabs(sl) / ratio;
      const auto neg = nw::directional_check(sl, [&](double t) { return -(2.0 + sl * t + 3.0 * t * t); }, rr);
      check(!neg.passed && neg.conclusive && std::fabs(neg.relative_difference - 2.0) <= 1e-9,
            "17: negated merit at slope/round-off " + std::to_string(ratio) + ": failed, conclusively");
      // ... and the consistent merit at the same ratio passes, conclusively
      const auto pos = nw::directional_check(sl, [&](double t) { return 2.0 + sl * t + 3.0 * t * t; }, rr);
      check(pos.passed && pos.conclusive && pos.step == 1.0,
            "17: consistent merit at slope/round-off " + std::to_string(ratio) + ": passed, conclusively");
    }
    // a slope resolvable at h = 1 only (|s| h >= ro / tol = 1e-12 holds at h = 1, not at 1e-1): conclusive there
    const double s3 = 5e-12;
    const auto edge = nw::directional_check(s3, [&](double t) { return 1.0 + s3 * t; }, 1e-14);
    check(edge.passed && edge.conclusive && edge.step == 1.0, "17: a small slope resolved at the largest h");
  }

  if (failures) {
    std::printf("%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("all checks passed\n");
  return 0;
}
