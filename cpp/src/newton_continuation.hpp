// The stage driver of the static Newton solves, and the directional-derivative check of a line search's merit.
// Internal: not installed.
//
// A static nonlinear solve is one or more Newton stages, each at a drive factor f in (0, 1]: every drive of the design
// (winding currents, the background field, superconducting bodies' offsets, fixed fluxoids, prescribed net currents,
// circuit targets) multiplied by f. `continuation` decides which stages run, from the outcome of each:
//
//   automatic ("auto"): one stage at f = 1 from the initial guess. If it converges, done; if it ends for any reason
//     other than the iteration cap, done with that reason. A capped first stage that is still progressing (the
//     smallest relative residual of its last few iterates at most `progress_residual`, relative to the stage's
//     reference, the residual of its drive at u = 0: Newton's endgame, typically the last active-set changes of a law
//     with a kink, where the residual is not monotone while the merit falls) is extended once from its own iterate,
//     with another cap of iterations; it is not restarted. The rule is a heuristic of bounded cost: at most one more
//     cap of iterations, the first stage only. After the cap (and the extension, if any), a
//     continuation in f starts from the accepted factor a = 0 with the step d = first_step: the trial
//     f = min(1, a + d) runs from a, and d becomes the step actually tried, f - a; a converged trial is accepted
//     (a = f; done when f = 1) and d doubles; a capped trial is discarded and d halves, and below min_step the solve
//     ends with `continuation_step_underflow`; any other reason ends the solve with it. No (factor, from) pair is run
//     twice. A reason other than the cap is never swallowed and never continued: on a convex problem a collapsed line
//     search, a failed linear solve or a non-finite law value is an inconsistency, not a hard problem.
//   explicit: the given factors in order, each stage from the previous factor (the first from 0); the first stage
//     that does not converge ends the solve with its reason. [1] is a single stage at the full drive. No extension.
//
// The factors of the automatic rule are dyadic rationals (sums of powers of two), so they are exact in floating point.
//
// `directional_check` compares a merit's central difference along a direction with the slope the residual gives;
// it is run where a line search finds no acceptable step. On a convex merit with a consistent residual the two agree
// to within the merit's round-off.
//
// No MFEM type: the unit test (cpp/tests/test_newton_continuation.cpp) calls this without the engines.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

namespace axmp::newton {

enum class Reason {
  converged,
  line_search_collapsed,
  iteration_cap,
  linear_solve_failed,
  law_not_finite,
  continuation_step_underflow
};

inline const char* name(Reason r) {
  switch (r) {
    case Reason::converged: return "converged";
    case Reason::line_search_collapsed: return "line_search_collapsed";
    case Reason::iteration_cap: return "iteration_cap";
    case Reason::linear_solve_failed: return "linear_solve_failed";
    case Reason::law_not_finite: return "law_not_finite";
    case Reason::continuation_step_underflow: return "continuation_step_underflow";
  }
  return "converged";
}

// The outcome of one Newton stage: why it ended, its iterations, and the relative residual of its last iterate (the
// residual over the stage's reference, the residual of its drive at u = 0; NaN when not known), read for a capped
// stage.
struct StageOutcome {
  Reason reason = Reason::converged;
  int iterations = 0;
  double relative_residual = std::numeric_limits<double>::quiet_NaN();
  // the smallest relative residual of the stage's last kProgressWindow iterates, its final one included (NaN: not
  // known; the driver then reads relative_residual)
  double recent_min_residual = std::numeric_limits<double>::quiet_NaN();
};

// The iterates whose residuals tell whether a capped stage is still progressing.
constexpr int kProgressWindow = 3;

// The smallest of the last kProgressWindow values of `residuals` (in iteration order, the final iterate's last); NaN
// for none. A value that is not finite counts as not progressing (it never is the minimum unless all are).
inline double recent_minimum(const std::vector<double>& residuals) {
  double m = std::numeric_limits<double>::quiet_NaN();
  const size_t n = residuals.size(), k0 = n > static_cast<size_t>(kProgressWindow) ? n - kProgressWindow : 0;
  for (size_t k = k0; k < n; ++k)
    if (std::isfinite(residuals[k]) && !(residuals[k] >= m)) m = residuals[k];
  return m;
}

// One stage the driver ran: its factor, the factor of the state it started from (0: the initial guess), whether it
// continued the previous stage from that stage's own iterate (the extension), its outcome.
struct ContinuationStep {
  double factor = 1.0, from_factor = 0.0;
  Reason reason = Reason::converged;
  int iterations = 0;
  bool extension = false;
};

struct ContinuationSchedule {
  bool automatic = true;        // "auto"
  std::vector<double> factors;  // the explicit schedule (automatic == false): strictly increasing, the last 1
  double first_step = 0.5;
  double min_step = 1.0 / 1024;
  double progress_residual = 1e-4;  // a capped first stage at or below this relative residual is extended once
};

struct ContinuationResult {
  Reason reason = Reason::converged;    // converged, or why the solve stopped
  bool continued = false;               // the automatic continuation ran
  double reached_factor = 0.0;          // the factor of the last converged stage (0: none)
  std::vector<ContinuationStep> steps;  // every stage, in order
  int iterations = 0;                   // the sum over the steps
};

// stage(factor, from_factor, extension): one Newton stage at drive factor `factor`, started from the accepted state
// at `from_factor` (0: the initial guess computed at `factor`), or, with `extension`, from the previous stage's own
// final iterate (the same factor) with a new cap of iterations. The engine makes the stage's final state the
// accepted state if and only if the stage converged.
inline ContinuationResult continuation(const ContinuationSchedule& s,
                                       const std::function<StageOutcome(double, double, bool)>& stage) {
  ContinuationResult res;
  StageOutcome last;
  auto run = [&](double f, double from, bool extension = false) {
    last = stage(f, from, extension);
    res.steps.push_back({f, from, last.reason, last.iterations, extension});
    res.iterations += last.iterations;
    if (last.reason == Reason::converged) res.reached_factor = f;
    return last.reason;
  };
  if (!s.automatic) {
    double from = 0.0;
    for (double f : s.factors) {
      const Reason r = run(f, from);
      if (r != Reason::converged) {
        res.reason = r;
        return res;
      }
      from = f;
    }
    res.reason = Reason::converged;
    return res;
  }
  Reason first = run(1.0, 0.0);
  const double progress =
      std::isfinite(last.recent_min_residual) ? last.recent_min_residual : last.relative_residual;
  if (first == Reason::iteration_cap && progress <= s.progress_residual) first = run(1.0, 0.0, true);
  if (first != Reason::iteration_cap) {
    res.reason = first;
    return res;
  }
  res.continued = true;
  double accepted = 0.0, d = s.first_step;
  for (;;) {
    const double f = std::min(1.0, accepted + d);
    d = f - accepted;  // the step actually tried (exact: both are dyadic)
    const Reason r = run(f, accepted);
    if (r == Reason::converged) {
      accepted = f;
      if (f == 1.0) {
        res.reason = Reason::converged;
        return res;
      }
      d *= 2.0;
    } else if (r == Reason::iteration_cap) {
      d *= 0.5;
      if (d < s.min_step) {
        res.reason = Reason::continuation_step_underflow;
        return res;
      }
    } else {
      res.reason = r;
      return res;
    }
  }
}

struct DirectionalCheck {
  double slope = 0, fd_slope = 0, relative_difference = 0, step = 0, roundoff = 0;
  bool passed = false, conclusive = false;
};

// The merit's central difference fd(h) = (merit(h) - merit(-h)) / (2h) at h = 1, 1/10, ..., 1e-4 (in units of the
// direction) against the residual's slope. Its error is truncation (zero for a quadratic merit, O(h) of the slope
// across a kink) plus round-off, about roundoff / h with `roundoff` the merit's own round-off scale. An h resolves the
// comparison when the round-off stays within the tolerance's share of the slope, |slope| h >= roundoff / tol; there
// the two agree when |fd - slope| <= tol max(|slope|, |fd|) + roundoff / h. The verdict is taken on resolved h only:
// passed at the largest resolved h that agrees; when every resolved h disagrees, failed at the smallest resolved h
// (the least truncation the round-off allows); an unresolved agreement never overrides a resolved disagreement.
// When no h resolves (a slope within the merit's round-off), h = 1 is reported with `conclusive` false.
inline DirectionalCheck directional_check(double slope, const std::function<double(double)>& merit, double roundoff,
                                          double tol = 1e-2) {
  struct At {
    double h, fd, rel;
    bool agree, resolved;
  };
  std::vector<At> at;
  for (const double h : {1.0, 1e-1, 1e-2, 1e-3, 1e-4}) {
    const double fd = (merit(h) - merit(-h)) / (2.0 * h);
    const double scale = std::max(std::fabs(slope), std::fabs(fd));
    const double diff = std::fabs(fd - slope);
    at.push_back({h, fd, diff / std::max(scale, 1e-300), diff <= tol * scale + roundoff / h,
                  std::isfinite(fd) && std::isfinite(slope) && std::fabs(slope) * h >= roundoff / tol});
  }
  const At* pick = nullptr;
  bool passed = false, conclusive = false;
  for (const At& a : at)  // the largest resolved h that agrees
    if (a.resolved && a.agree) {
      pick = &a;
      passed = conclusive = true;
      break;
    }
  if (!pick)  // every resolved h disagrees: the smallest of them
    for (auto it = at.rbegin(); it != at.rend(); ++it)
      if (it->resolved) {
        pick = &*it;
        conclusive = true;
        break;
      }
  if (!pick) {  // nothing resolves: h = 1, inconclusive
    pick = &at.front();
    passed = pick->agree;
  }
  DirectionalCheck c;
  c.slope = slope;
  c.fd_slope = pick->fd;
  c.relative_difference = pick->rel;
  c.step = pick->h;
  c.roundoff = roundoff;
  c.passed = passed;
  c.conclusive = conclusive;
  return c;
}

}  // namespace axmp::newton
