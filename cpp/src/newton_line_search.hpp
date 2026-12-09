// The backtracking line search of a damped Newton iteration on a merit functional. Internal: not installed.
//
// An Armijo search: along a Newton direction d with the merit Pi(t) = Pi(u + t d) and its slope s = dPi/dt at t = 0
// (s < 0 for a descent direction), the trials t = 1, 1/2, 1/4, ... are tried in order and the first that satisfies
//   Pi(t) <= Pi(0) + c1 t s                                  (sufficient decrease)
// is accepted. Near convergence the change of the merit falls below its round-off, where the comparison says nothing;
// there (|Pi(t) - Pi(0)| <= roundoff) a trial is accepted when the residual norm falls instead. A trial whose merit
// rises beyond round-off is never accepted, whatever its residual, and a non-finite merit never qualifies. A direction
// whose slope is not negative is no descent direction: no trial is accepted. When no trial qualifies the step is 0: the
// caller keeps its iterate (a "collapse"; on a convex merit with a consistent slope this means an inconsistency of the
// merit, its gradient or the round-off scale, not a hard problem).
//
// No MFEM type: the unit test (cpp/tests/test_newton_line_search.cpp) calls this without the engine.
#pragma once

#include <cmath>
#include <functional>

namespace axmp::newton {

// What accepted the step: the sufficient-decrease test, the residual test within round-off, or nothing.
enum class Accepted { merit, residual, none };

inline const char* name(Accepted a) {
  switch (a) {
    case Accepted::merit: return "merit";
    case Accepted::residual: return "residual";
    case Accepted::none: break;
  }
  return "none";
}

struct LineSearchResult {
  double step = 0.0;                    // the accepted t; 0 when no trial qualifies
  int halvings = 0;                     // trials rejected before the accepted one (all of them when none)
  double merit = 0.0;                   // merit(step), or Pi0 when none qualifies
  Accepted accepted_by = Accepted::none;
  int merit_evaluations = 0, residual_evaluations = 0;
};

// Trials t_k = 2^-k, k = 0 .. max_trials - 1, in order (t halved by `t *= 0.5`). Accept the first t with
//   merit(t) <= Pi0 + c1 * t * slope                                     -> Accepted::merit
// or, when |merit(t) - Pi0| <= roundoff, with residual(t) < res0          -> Accepted::residual
// residual(t) is called only in the second case. A non-finite merit never qualifies. A slope that is not negative
// (or not finite) -> no trial is evaluated, step 0. No trial qualifies -> step 0.
inline LineSearchResult armijo(double Pi0, double slope, double res0, double roundoff,
                               const std::function<double(double)>& merit,
                               const std::function<double(double)>& residual, double c1 = 1e-4,
                               int max_trials = 30) {
  LineSearchResult r;
  r.merit = Pi0;
  if (!(slope < 0)) return r;  // not a descent direction (or NaN): never accept a step along it
  double t = 1.0;
  for (int k = 0; k < max_trials; ++k, t *= 0.5) {
    const double m = merit(t);
    ++r.merit_evaluations;
    if (std::isfinite(m)) {
      if (m <= Pi0 + c1 * t * slope) {
        r.step = t;
        r.halvings = k;
        r.merit = m;
        r.accepted_by = Accepted::merit;
        return r;
      }
      if (std::fabs(m - Pi0) <= roundoff) {
        const double res = residual(t);
        ++r.residual_evaluations;
        if (res < res0) {
          r.step = t;
          r.halvings = k;
          r.merit = m;
          r.accepted_by = Accepted::residual;
          return r;
        }
      }
    }
  }
  r.step = 0.0;
  r.halvings = max_trials < 0 ? 0 : max_trials;
  r.merit = Pi0;
  r.accepted_by = Accepted::none;
  return r;
}

}  // namespace axmp::newton
