// The decisions of an inexact Newton iteration whose linear solves are iterative (the 3D static solve with
// `solver.static.linear`, docs/design_format.md). Internal: not installed. No MFEM type: the unit test
// (cpp/tests/test_newton_inexact.cpp) calls this without the engine.
//
// - The forcing term: the relative tolerance of the step solve of Newton iteration k, from Eisenstat and Walker
//   (1996), "Choosing the forcing terms in an inexact Newton method", SIAM J. Sci. Comput. 17, 16-32, choice 2
//   (eta_k = gamma (|F_k| / |F_(k-1)|)^alpha), with their safeguard against a forcing term that falls too fast
//   (eta_k >= gamma eta_(k-1)^alpha when that is above a threshold) and the safeguard against oversolving the last
//   iteration of Kelley (1995), "Iterative Methods for Linear and Nonlinear Equations", SIAM, section 6.3
//   (eta_k >= 0.5 target / |F_k|: the step need not be solved far beyond what the stopping test asks for), bounded by
//   eta_max < 1 (every step contracts the linear model) and by eta_min, the fixed tolerance (never tighter than the
//   exact Newton iteration's solves). Choice 2 gives local quadratic convergence (their theorem 2.3) while the early
//   solves stay loose. The tolerance is the Krylov method's own relative reduction (of the preconditioned residual for
//   PCG), not |F + J s| / |F| in the norm of the nonlinear residual. The asymptotic rate does not depend on the norm,
//   but a constant forcing term contracts the residual only in the norm it is enforced in: in another the true
//   reduction can be up to sqrt(kappa) times larger (measured: up to 17 times at 1e-2), so the engine also bounds the
//   true residual of a step. The defaults below are Eisenstat and Walker's; the 3D engine caps the forcing term
//   lower (its eta0 and eta_max).
// - decades(tol): the number of decades a relative tolerance asks for. CG needs about sqrt(kappa)/2 iterations per
//   decade after a start-up, so the iterations per requested decade measure the preconditioned operator's condition and
//   compare between a loose and a tight solve, where raw counts do not (for a solve of a few iterations, CG's start-up,
//   it measures nothing: the engine floors the counts it passes to the lagging rule).
// - The lagging rule of an AMS hierarchy: keep the hierarchy while the last step's iterations per decade stay at or
//   below `factor` times those of the step that built it (the reference is the building step's, so the rule cannot
//   drift upwards with the counts). Integers converted to double (exact below 2^53): every rank decides alike.
// - The descent check of a direction from an inexact solve: a negative slope is accepted; otherwise the solve is
//   repeated a hundredfold tighter, down to the fixed tolerance; at the fixed tolerance the direction goes to the line
//   search, which refuses it. From eta_max = 0.9 the ladder reaches 1e-11 in at most 6 tightenings: it cannot loop.
//   PCG from zero makes its own system's model decrease (b.d = d.Kd > 0) at any iteration count; the slope the
//   engine computes after its gradient projection is that model value up to the H1 solves of the projection and, with
//   free masters, the masters' increments (a projection that was not the cleaning's exact adjoint made it positive near
//   convergence with a superconducting body). The check guards what remains (round-off, the masters, FGMRES); the
//   engine's fallback to fixed-tolerance steps guards slow progress. With FGMRES a negative slope carries no angle
//   bound: inexact Newton with FGMRES is empirical.
#pragma once

#include <algorithm>
#include <cmath>

namespace axmp::newton {

// Eisenstat and Walker (1996), choice 2, with the safeguards of Kelley (1995), section 6.3.
struct Forcing {
  double eta0 = 0.5;       // the first iteration of a stage (EW 1996's experiments)
  double eta_max = 0.9;
  double gamma = 0.9;
  double alpha = 2.0;
  double threshold = 0.1;  // the fast-fall safeguard applies when gamma * eta_prev^alpha > threshold
  double eta_min = 1e-11;  // never tighter than the fixed tolerance (the engine passes its own)
};

namespace detail {
inline bool positive(double x) { return std::isfinite(x) && x > 0; }
}  // namespace detail

// The forcing term of Newton iteration k (0: the first of a stage) at the relative residual `res`, after the iteration
// with residual `res_prev` solved to `eta_prev` (the previous forcing term), for the stopping residual `target`.
//   res not finite and positive: eta_min (nothing to measure against).
//   k <= 0, or res_prev or eta_prev not finite and positive: eta_B = eta0.
//   else: eta_A = gamma (res/res_prev)^alpha; s = gamma eta_prev^alpha; eta_B = s > threshold ? max(eta_A, s) : eta_A.
//   t = target if finite and positive, else 0.
//   return max(min(eta_max, max(eta_B, 0.5 t / res)), eta_min).
inline double forcing_term(const Forcing& f, int k, double res, double res_prev, double eta_prev, double target) {
  using detail::positive;
  if (!positive(res)) return f.eta_min;
  double eta_b;
  if (k <= 0 || !positive(res_prev) || !positive(eta_prev)) {
    eta_b = f.eta0;
  } else {
    const double eta_a = f.gamma * std::pow(res / res_prev, f.alpha);
    const double s = f.gamma * std::pow(eta_prev, f.alpha);
    eta_b = s > f.threshold ? std::max(eta_a, s) : eta_a;
  }
  const double t = positive(target) ? target : 0.0;
  const double eta = std::min(f.eta_max, std::max(eta_b, 0.5 * t / res));
  return std::max(eta, f.eta_min);
}

// ceil(-log10(tol) - 1e-9) clamped to [1, 30]; a tol that is not finite and positive: 30.
inline int decades(double tol) {
  if (!detail::positive(tol)) return 30;
  const double d = std::ceil(-std::log10(tol) - 1e-9);
  return static_cast<int>(std::min(30.0, std::max(1.0, d)));
}

// The lagging state of one Newton stage.
struct LagState {
  bool built = false;            // a hierarchy exists (this stage)
  int reference_iterations = 1;  // max(1, iterations) of the step that built it
  int reference_decades = 1;
  int last_iterations = 0;       // of the last step
  int last_decades = 1;
  int reused_steps = 0;          // steps solved with it after the building one
};

// Whether the next step builds a hierarchy. factor <= 0 (or NaN): always. No hierarchy yet: yes. Else when
//   last_iterations * reference_decades > factor * reference_iterations * last_decades   (equal is kept).
inline bool must_rebuild(const LagState& s, double factor) {
  if (!(factor > 0) || !s.built) return true;
  return static_cast<double>(s.last_iterations) * static_cast<double>(s.reference_decades) >
         factor * static_cast<double>(s.reference_iterations) * static_cast<double>(s.last_decades);
}

// After a step: `built` (its hierarchy was built for it) makes it the reference, (max(1, iterations), decades), with
// no reuse yet; else one more reuse. Always: the last step is (iterations, decades).
inline void record_step(LagState& s, bool built, int iterations, int decades_of_step) {
  if (built) {
    s.built = true;
    s.reference_iterations = std::max(1, iterations);
    s.reference_decades = decades_of_step;
    s.reused_steps = 0;
  } else {
    ++s.reused_steps;
  }
  s.last_iterations = iterations;
  s.last_decades = decades_of_step;
}

enum class Descent { accept, tighten, give_up };

inline const char* name(Descent d) {
  switch (d) {
    case Descent::accept: return "accept";
    case Descent::tighten: return "tighten";
    case Descent::give_up: break;
  }
  return "give_up";
}

struct DescentDecision {
  Descent action = Descent::give_up;
  double tolerance = 0;
};

// The slope g.d of a direction solved to `tol`, with the fixed tolerance `tight`:
//   slope or tol not finite: give_up (tolerance = tol). slope < 0: accept (tol).
//   tol > tight: tighten to max(tight, tol * 1e-2). Else: give_up (tol).
inline DescentDecision check_descent(double slope, double tol, double tight) {
  DescentDecision d;
  d.tolerance = tol;
  if (!std::isfinite(slope) || !std::isfinite(tol)) return d;
  if (slope < 0) {
    d.action = Descent::accept;
    return d;
  }
  if (tol > tight) {
    d.action = Descent::tighten;
    d.tolerance = std::max(tight, tol * 1e-2);
  }
  return d;
}

}  // namespace axmp::newton
