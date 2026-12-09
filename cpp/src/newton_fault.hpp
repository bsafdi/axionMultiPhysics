// The test hook of the static Newton solves (both static engines): AXMP_TEST_NEWTON_FAULT makes a reason a static
// solve can end with deterministic, for the tests of its reporting (docs/developer/testing.md). Internal: not
// installed. Values:
//   merit_sign        every merit evaluation of the line search and of the directional check returns its negative
//                     (the residual, the tangent and the outputs are unchanged): a merit inconsistent with its residual,
//                     as a law whose energy does not integrate its H would give;
//   linear_solve:<k>  the linear solve of Newton iteration k (k >= 0) of the first stage reports a failure;
//   nonfinite:<k>     the residual norm at the start of Newton iteration k (k >= 1) of the first stage is NaN;
//   collapse:<k>      the line search of Newton iteration k (k >= 0) of the first stage finds no step (the merit and
//                     the residual are unchanged, so the directional check sees a consistent merit);
//   ascent:<k>        3D with solver.static.linear: the direction returned by the first step solve of Newton
//                     iteration k (k >= 0) of the first stage is negated before the descent check (a stand-in for a
//                     Krylov result that is not a descent direction; a repeated solve is not negated);
//   lagged_solve:<k>  3D with solver.static.linear and lagging: the step solve of Newton iteration k (k >= 0) of the
//                     first stage reports a failure when its AMS hierarchy was kept from an earlier step (the repeat on
//                     a new hierarchy is not failed);
//   inexact_cap:<n>   3D with inexact steps: every step solve of an inexact run may take at most n Krylov iterations
//                     (n >= 1) and fails when it does not reach its tolerance within them (a real failed solve, with its
//                     warning and residual); the fixed-tolerance run of the fallback is not capped.
// Unset or empty: no fault. Any other value is refused (before meshing: the engines check it where they check their
// other environment settings).
#pragma once

#include <cerrno>
#include <cstdlib>
#include <string>

#include "axionmultiphysics/core.hpp"

namespace axmp::newton {

struct Fault {
  enum class Kind { none, merit_sign, linear_solve, nonfinite, collapse, ascent, lagged_solve, inexact_cap } kind =
      Kind::none;
  int iteration = -1;
  bool merit_sign() const { return kind == Kind::merit_sign; }
  // the fault applies to Newton iteration `it` of stage `stage` (0: the first stage of the solve)
  bool linear_solve_at(int stage, int it) const { return kind == Kind::linear_solve && stage == 0 && it == iteration; }
  bool nonfinite_at(int stage, int it) const { return kind == Kind::nonfinite && stage == 0 && it == iteration; }
  bool collapse_at(int stage, int it) const { return kind == Kind::collapse && stage == 0 && it == iteration; }
  bool ascent_at(int stage, int it) const { return kind == Kind::ascent && stage == 0 && it == iteration; }
  bool lagged_solve_at(int stage, int it) const { return kind == Kind::lagged_solve && stage == 0 && it == iteration; }
  int inexact_cap() const { return kind == Kind::inexact_cap ? iteration : 0; }  // 0: none
  bool active() const { return kind != Kind::none; }
};

inline Fault test_fault() {
  Fault f;
  const char* v = std::getenv("AXMP_TEST_NEWTON_FAULT");
  if (!v || !*v) return f;
  const std::string s(v);
  auto index = [&](const std::string& prefix, int lo) {
    const std::string tail = s.substr(prefix.size());
    char* end = nullptr;
    errno = 0;
    const long k = std::strtol(tail.c_str(), &end, 10);
    if (tail.empty() || *end != '\0' || errno == ERANGE || k < lo || k > 100000) return -1;
    return static_cast<int>(k);
  };
  if (s == "merit_sign") {
    f.kind = Fault::Kind::merit_sign;
  } else if (s.rfind("linear_solve:", 0) == 0 && index("linear_solve:", 0) >= 0) {
    f.kind = Fault::Kind::linear_solve;
    f.iteration = index("linear_solve:", 0);
  } else if (s.rfind("nonfinite:", 0) == 0 && index("nonfinite:", 1) >= 1) {
    f.kind = Fault::Kind::nonfinite;
    f.iteration = index("nonfinite:", 1);
  } else if (s.rfind("collapse:", 0) == 0 && index("collapse:", 0) >= 0) {
    f.kind = Fault::Kind::collapse;
    f.iteration = index("collapse:", 0);
  } else if (s.rfind("ascent:", 0) == 0 && index("ascent:", 0) >= 0) {
    f.kind = Fault::Kind::ascent;
    f.iteration = index("ascent:", 0);
  } else if (s.rfind("lagged_solve:", 0) == 0 && index("lagged_solve:", 0) >= 0) {
    f.kind = Fault::Kind::lagged_solve;
    f.iteration = index("lagged_solve:", 0);
  } else if (s.rfind("inexact_cap:", 0) == 0 && index("inexact_cap:", 1) >= 1) {
    f.kind = Fault::Kind::inexact_cap;
    f.iteration = index("inexact_cap:", 1);
  } else {
    throw Error("AXMP_TEST_NEWTON_FAULT='" + s + "' is not a fault of the static Newton solves' test hook", "",
                "Unset it; its values are merit_sign, linear_solve:<k> (k >= 0), nonfinite:<k> (k >= 1), collapse:<k> "
                "(k >= 0), ascent:<k> (k >= 0), lagged_solve:<k> (k >= 0) and inexact_cap:<n> (n >= 1) "
                "(docs/developer/testing.md).");
  }
  return f;
}

// The warning a solve under an active fault carries (empty without one): the hook changes the solve's course.
inline std::string fault_warning() {
  const Fault f = test_fault();
  if (!f.active()) return {};
  return "test hook AXMP_TEST_NEWTON_FAULT='" + std::string(std::getenv("AXMP_TEST_NEWTON_FAULT")) +
         "' is active: the static Newton solve was perturbed on purpose (tests only); its results are not a solution";
}

}  // namespace axmp::newton
