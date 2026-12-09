// Shared time-stepping machinery of the transient analyses, independent of any finite-element engine: BDF1/BDF2
// coefficients on variable steps, the local-error estimator, waveforms, the step-size controller, the energy ledger,
// the series table with its decimation, and a deterministic stored-zip .npz writer. Header only, internal (not
// installed). Units: seconds, joules, watts; nothing here converts units.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <fstream>
#include <functional>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace axmp::transient {

// ---------------------------------------------------------------------------------------------------- BDF

// D x_{n+1} = (alpha (x_{n+1} - x_n) - beta (x_n - x_{n-1})) / dt
struct Bdf {
  double alpha = 1.0;
  double beta = 0.0;
  static Bdf euler() { return Bdf{1.0, 0.0}; }
  // rho = dt / dt_prev
  static Bdf bdf2(double rho) {
    if (!(rho > 0.0) || !std::isfinite(rho)) throw std::invalid_argument("Bdf::bdf2: the step ratio must be in (0, inf)");
    return Bdf{(1.0 + 2.0 * rho) / (1.0 + rho), rho * rho / (1.0 + rho)};
  }
};

// Error estimate e = theta (x_{n+1} - x_pred).
inline double estimator_theta(int order, double dt, double dt_prev, double dt_prev2) {
  if (order == 1) {
    if (!(dt > 0.0) || !(dt_prev > 0.0)) throw std::invalid_argument("estimator_theta: steps must be positive");
    return dt / (2.0 * dt + dt_prev);
  }
  if (order == 2) {
    if (!(dt > 0.0) || !(dt_prev > 0.0) || !(dt_prev2 > 0.0))
      throw std::invalid_argument("estimator_theta: steps must be positive");
    const double rho = dt / dt_prev;
    const double ec = dt * dt * dt * (1.0 + rho) * (1.0 + rho) / (6.0 * rho * (1.0 + 2.0 * rho));
    const double ep = dt * (dt + dt_prev) * (dt + dt_prev + dt_prev2) / 6.0;
    return ec / (ec + ep);
  }
  throw std::invalid_argument("estimator_theta: the order must be 1 or 2");
}

// Weights of x_n, x_{n-1}, x_{n-2} of the interpolating polynomial, evaluated at t_n + dt.
inline std::array<double, 3> predictor_weights(int degree, double dt, double dt_prev, double dt_prev2) {
  if (degree == 0) return {1.0, 0.0, 0.0};
  if (degree == 1) {
    if (!(dt > 0.0) || !(dt_prev > 0.0)) throw std::invalid_argument("predictor_weights: steps must be positive");
    const double r = dt / dt_prev;
    return {1.0 + r, -r, 0.0};
  }
  if (degree == 2) {
    if (!(dt > 0.0) || !(dt_prev > 0.0) || !(dt_prev2 > 0.0))
      throw std::invalid_argument("predictor_weights: steps must be positive");
    const double d1 = dt_prev, d2 = dt_prev2;
    return {(dt + d1) * (dt + d1 + d2) / (d1 * (d1 + d2)), -dt * (dt + d1 + d2) / (d1 * d2),
            dt * (dt + d1) / (d2 * (d1 + d2))};
  }
  throw std::invalid_argument("predictor_weights: the degree must be 0, 1 or 2");
}

// ---------------------------------------------------------------------------------------------------- waveforms

class Waveform {
 public:
  Waveform() = default;
  static Waveform constant(double value) {
    Waveform w;
    w.constant_ = value;
    return w;
  }
  // Piecewise linear through the nodes, held constant outside; every node is a break.
  static Waveform table(std::vector<double> times_s, std::vector<double> values, double period_s = 0.0) {
    std::vector<double> br = times_s;
    return make_table(std::move(times_s), std::move(values), std::move(br), period_s);
  }
  // The same function with only the declared breaks.
  static Waveform table_with_breaks(std::vector<double> times_s, std::vector<double> values, std::vector<double> breaks_s,
                                    double period_s = 0.0) {
    return make_table(std::move(times_s), std::move(values), std::move(breaks_s), period_s);
  }
  static Waveform expression(std::function<double(double)> f, std::vector<double> breaks_s = {}, double period_s = 0.0) {
    if (!f) throw std::invalid_argument("Waveform::expression: empty function");
    check_period(period_s);
    Waveform w;
    w.f_ = std::move(f);
    w.breaks_ = clean_breaks(std::move(breaks_s));
    w.period_ = period_s;
    return w;
  }

  double value(double t) const {
    if (f_) return f_(t);
    if (!table_) return constant_;
    const std::vector<double>& x = times_;
    if (std::isnan(t)) return t;
    if (t <= x.front()) return vals_.front();
    if (t >= x.back()) return vals_.back();
    const std::size_t i = std::size_t(std::upper_bound(x.begin(), x.end(), t) - x.begin()) - 1;
    if (t == x[i]) return vals_[i];
    const double s = (t - x[i]) / (x[i + 1] - x[i]);
    return vals_[i] + s * (vals_[i + 1] - vals_[i]);
  }

  // Signed: integral(t1, t0) = -integral(t0, t1).
  double integral(double t0, double t1) const {
    if (t0 == t1) return 0.0;
    if (t1 < t0) return -integral(t1, t0);
    if (f_) {
      std::vector<double> pts{t0};
      for (double b : breaks_)
        if (b > t0 && b < t1) pts.push_back(b);
      pts.push_back(t1);
      double sum = 0.0;
      const double g = std::sqrt(0.6);
      for (std::size_t i = 0; i + 1 < pts.size(); ++i) {
        const double a = pts[i], b = pts[i + 1], m = 0.5 * (a + b), h = 0.5 * (b - a);
        sum += h * (5.0 / 9.0 * f_(m - h * g) + 8.0 / 9.0 * f_(m) + 5.0 / 9.0 * f_(m + h * g));
      }
      return sum;
    }
    if (!table_) return constant_ * (t1 - t0);
    std::vector<double> pts{t0};
    for (double x : times_)
      if (x > t0 && x < t1) pts.push_back(x);
    pts.push_back(t1);
    double sum = 0.0;
    for (std::size_t i = 0; i + 1 < pts.size(); ++i)
      sum += (pts[i + 1] - pts[i]) * (value(pts[i]) + value(pts[i + 1])) / 2.0;
    return sum;
  }

  const std::vector<double>& breaks() const { return breaks_; }
  double period_s() const { return period_; }
  bool is_table() const { return table_; }

 private:
  static void check_period(double p) {
    if (!(p >= 0.0) || !std::isfinite(p)) throw std::invalid_argument("Waveform: the period must be finite and >= 0");
  }
  static std::vector<double> clean_breaks(std::vector<double> b) {
    for (double x : b)
      if (!std::isfinite(x)) throw std::invalid_argument("Waveform: breaks must be finite");
    std::sort(b.begin(), b.end());
    b.erase(std::unique(b.begin(), b.end()), b.end());
    return b;
  }
  static Waveform make_table(std::vector<double> t, std::vector<double> v, std::vector<double> br, double period_s) {
    if (t.size() != v.size() || t.empty()) throw std::invalid_argument("Waveform::table: sizes must be equal and >= 1");
    for (std::size_t i = 0; i < t.size(); ++i) {
      if (!std::isfinite(t[i]) || !std::isfinite(v[i])) throw std::invalid_argument("Waveform::table: values must be finite");
      if (i > 0 && !(t[i] > t[i - 1])) throw std::invalid_argument("Waveform::table: times must be strictly increasing");
    }
    check_period(period_s);
    Waveform w;
    w.table_ = true;
    w.times_ = std::move(t);
    w.vals_ = std::move(v);
    w.breaks_ = clean_breaks(std::move(br));
    w.period_ = period_s;
    return w;
  }

  double constant_ = 0.0;
  bool table_ = false;
  std::vector<double> times_, vals_;
  std::function<double(double)> f_;
  std::vector<double> breaks_;
  double period_ = 0.0;
};

// ---------------------------------------------------------------------------------------------------- controller

enum class Reference { half_steps, predictor };
enum class StopReason { none, step_underflow, rejection_limit, newton_failed };
inline const char* name(StopReason r) {
  switch (r) {
    case StopReason::none: return "";
    case StopReason::step_underflow: return "step_underflow";
    case StopReason::rejection_limit: return "rejection_limit";
    case StopReason::newton_failed: return "newton_failed";
  }
  return "";
}

struct Limits {
  double first_step_s = 0, max_step_s = 0, min_step_s = 0;
};

namespace detail {
// The smallest gap between consecutive points of {0}, the breaks in (0, t_end), the saved times in (0, t_end] and t_end,
// and the first break in (0, t_end) (t_end when there is none).
inline void stop_gaps(double t_end_s, const std::vector<double>& breaks_s, const std::vector<double>& save_times_s,
                      double& gap, double& first_segment) {
  std::vector<double> pts{0.0, t_end_s};
  first_segment = t_end_s;
  for (double b : breaks_s)
    if (std::isfinite(b) && b > 0.0 && b < t_end_s) {
      pts.push_back(b);
      first_segment = std::min(first_segment, b);
    }
  for (double v : save_times_s)
    if (std::isfinite(v) && v > 0.0 && v <= t_end_s) pts.push_back(v);
  std::sort(pts.begin(), pts.end());
  pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
  gap = t_end_s;
  for (std::size_t i = 0; i + 1 < pts.size(); ++i) gap = std::min(gap, pts[i + 1] - pts[i]);
}
inline void check_period(double period_s) {
  if (std::isnan(period_s) || std::isinf(period_s) || period_s < 0.0)
    throw std::invalid_argument("period_s must be finite and >= 0");
}
}  // namespace detail

inline Limits default_limits(double t_end_s, const std::vector<double>& breaks_s, double period_s,
                             const std::vector<double>& save_times_s = {}) {
  if (!(t_end_s > 0.0) || !std::isfinite(t_end_s)) throw std::invalid_argument("default_limits: t_end must be > 0 and finite");
  detail::check_period(period_s);
  double g, s1;
  detail::stop_gaps(t_end_s, breaks_s, save_times_s, g, s1);
  const double eps = std::numeric_limits<double>::epsilon();
  Limits l;
  l.max_step_s = t_end_s / 20.0;
  if (period_s > 0.0) l.max_step_s = std::min(l.max_step_s, period_s / 40.0);
  l.min_step_s = std::max(64.0 * eps * t_end_s, std::min(1e-10 * t_end_s, 1e-6 * g));
  l.first_step_s = std::min(l.max_step_s, std::max(l.min_step_s, 1e-3 * s1));
  return l;
}

struct ControllerOptions {
  double t_end_s = 0.0;
  int order = 2;
  double rtol = 1e-3;
  double first_step_s = 0.0;
  double max_step_s = 0.0;
  double min_step_s = 0.0;
  int rejection_limit = 12;
  std::vector<double> breaks_s;
  std::vector<double> save_times_s;
  double period_s = 0.0;
  int steps = 0;
  double step_s = 0.0;
  std::vector<double> steps_s;
};

struct Attempt {
  double t = 0.0;
  double t_new = 0.0;
  double dt = 0.0;
  int order = 1;
  Bdf bdf;
  int since_restart = 0;
  double dt_prev = 0.0;
  double dt_prev2 = 0.0;
  Reference reference = Reference::half_steps;
  double theta = 2.0;
  std::array<double, 3> predictor{1.0, 0.0, 0.0};
  int exponent = 2;
  bool ends_on_break = false, ends_on_save = false, ends_on_end = false;
};

class Controller {
 public:
  explicit Controller(const ControllerOptions& options) : o_(options) {
    if (!(o_.t_end_s > 0.0) || !std::isfinite(o_.t_end_s)) throw std::invalid_argument("Controller: t_end must be > 0 and finite");
    if (o_.order != 1 && o_.order != 2) throw std::invalid_argument("Controller: the order must be 1 or 2");
    if (!(o_.rtol > 0.0) || !std::isfinite(o_.rtol)) throw std::invalid_argument("Controller: rtol must be > 0 and finite");
    if (o_.rejection_limit < 1) throw std::invalid_argument("Controller: rejection_limit must be >= 1");
    if (o_.steps < 0) throw std::invalid_argument("Controller: steps must be >= 0");
    if (!(o_.step_s >= 0.0) || !std::isfinite(o_.step_s)) throw std::invalid_argument("Controller: step_s must be finite and >= 0");
    const int nfixed = (o_.steps > 0) + (o_.step_s > 0.0) + (!o_.steps_s.empty());
    if (nfixed > 1) throw std::invalid_argument("Controller: at most one of steps, step_s, steps_s");
    for (double b : o_.breaks_s)
      if (!std::isfinite(b)) throw std::invalid_argument("Controller: a break is not finite");
    for (double s : o_.save_times_s)
      if (!std::isfinite(s)) throw std::invalid_argument("Controller: a saved time is not finite");
    for (std::size_t i = 0; i < o_.steps_s.size(); ++i) {
      const double s = o_.steps_s[i];
      if (!std::isfinite(s) || !(s > 0.0) || s > o_.t_end_s) throw std::invalid_argument("Controller: a listed step end is outside (0, t_end]");
      if (i > 0 && !(s > o_.steps_s[i - 1])) throw std::invalid_argument("Controller: listed step ends must increase strictly");
    }
    detail::check_period(o_.period_s);
    for (double v : {o_.first_step_s, o_.max_step_s, o_.min_step_s})
      if (!(v >= 0.0) || !std::isfinite(v)) throw std::invalid_argument("Controller: a step limit is negative or not finite");
    const double eps = std::numeric_limits<double>::epsilon();
    const double floor_s = 64.0 * eps * o_.t_end_s;
    double gap, seg;
    detail::stop_gaps(o_.t_end_s, o_.breaks_s, o_.save_times_s, gap, seg);
    const Limits d = default_limits(o_.t_end_s, o_.breaks_s, o_.period_s, o_.save_times_s);
    if (o_.max_step_s == 0.0) o_.max_step_s = d.max_step_s;
    if (o_.min_step_s == 0.0) {
      o_.min_step_s = d.min_step_s;
    } else {
      if (o_.min_step_s < floor_s) throw std::invalid_argument("Controller: min_step_s is below 64 eps t_end");
      if (o_.min_step_s > o_.max_step_s) throw std::invalid_argument("Controller: min_step_s exceeds max_step_s");
      o_.min_step_s = std::max(floor_s, std::min(o_.min_step_s, 1e-3 * gap));
    }
    if (o_.min_step_s > o_.max_step_s) throw std::invalid_argument("Controller: the minimum step exceeds max_step_s");
    if (o_.first_step_s == 0.0) o_.first_step_s = std::min(o_.max_step_s, std::max(o_.min_step_s, 1e-3 * seg));
    else if (o_.first_step_s > o_.max_step_s || o_.first_step_s < o_.min_step_s)
      throw std::invalid_argument("Controller: first_step_s is outside [min_step_s, max_step_s]");

    for (double b : o_.breaks_s)
      if (b > 0.0 && b < o_.t_end_s) breaks_.push_back(b);
    for (double s : o_.save_times_s)
      if (s > 0.0 && s <= o_.t_end_s) saves_.push_back(s);
    sort_unique(breaks_);
    sort_unique(saves_);
    stops_ = breaks_;
    stops_.insert(stops_.end(), saves_.begin(), saves_.end());
    stops_.push_back(o_.t_end_s);
    sort_unique(stops_);
    if (!o_.steps_s.empty()) {
      list_ = o_.steps_s;
      list_.insert(list_.end(), stops_.begin(), stops_.end());
      sort_unique(list_);
      fixed_ = true;
    } else if (o_.steps > 0) {
      for (int k = 1; k < o_.steps; ++k) list_.push_back(static_cast<double>(k) * o_.t_end_s / static_cast<double>(o_.steps));
      list_.insert(list_.end(), stops_.begin(), stops_.end());
      sort_unique(list_);
      fixed_ = true;
    } else if (o_.step_s > 0.0) {
      fixed_ = true;
      uniform_ = true;
      h_ = o_.step_s;
    } else {
      h_ = o_.first_step_s;
    }
  }

  bool done() const { return t_ == o_.t_end_s || stop_ != StopReason::none; }
  bool fixed() const { return fixed_; }
  double t() const { return t_; }
  double proposed_step() const {
    if (done()) return 0.0;
    return (fixed_ && !uniform_) ? next_stop() - t_ : h_;
  }
  int accepted() const { return accepted_; }
  int rejected() const { return rejected_; }
  int newton_failures() const { return newton_; }
  StopReason stop_reason() const { return stop_; }
  const ControllerOptions& options() const { return o_; }
  const std::vector<double>& breaks() const { return breaks_; }
  const std::vector<double>& save_times() const { return saves_; }

  Attempt next() const {
    if (done()) throw std::logic_error("Controller::next: the run is done");
    Attempt a;
    a.t = t_;
    const double p = next_stop();
    if (fixed_ && !uniform_) {
      a.t_new = p;
    } else {
      const double d = p - t_;
      if (d <= h_ * (1.0 + 1e-9)) a.t_new = p;
      else if (d < 2.0 * h_) a.t_new = t_ + d / 2.0;
      else if (uniform_) a.t_new = anchor_ + static_cast<double>(j_ + 1) * h_;
      else a.t_new = t_ + h_;
    }
    a.dt = a.t_new - a.t;
    int k = k_;
    if (fixed_ && k >= 1 && a.dt > 2.0 * dt1_ * (1.0 + 1e-9) + 2.0 * std::numeric_limits<double>::epsilon() * std::fabs(a.t_new))
      k = 0;  // a step above the ratio cap restarts the order
    a.since_restart = k;
    a.dt_prev = k >= 1 ? dt1_ : 0.0;
    a.dt_prev2 = k >= 2 ? dt2_ : 0.0;
    if (k == 0) {
      a.order = 1;
      a.reference = Reference::half_steps;
      a.theta = 2.0;
      a.predictor = {1.0, 0.0, 0.0};
      a.exponent = 2;
      a.bdf = Bdf::euler();
    } else if (o_.order == 1 || k == 1) {
      a.order = 1;
      a.reference = Reference::predictor;
      a.theta = estimator_theta(1, a.dt, a.dt_prev, 0.0);
      a.predictor = predictor_weights(1, a.dt, a.dt_prev, 0.0);
      a.exponent = 2;
      a.bdf = Bdf::euler();
    } else {
      a.order = 2;
      a.reference = Reference::predictor;
      a.theta = estimator_theta(2, a.dt, a.dt_prev, a.dt_prev2);
      a.predictor = predictor_weights(2, a.dt, a.dt_prev, a.dt_prev2);
      a.exponent = 3;
      a.bdf = Bdf::bdf2(a.dt / a.dt_prev);
    }
    a.ends_on_break = std::binary_search(breaks_.begin(), breaks_.end(), a.t_new);
    a.ends_on_save = std::binary_search(saves_.begin(), saves_.end(), a.t_new);
    a.ends_on_end = a.t_new == o_.t_end_s;
    return a;
  }

  bool acceptable(double err) const {
    if (err < 0.0) throw std::invalid_argument("Controller: the error must be >= 0");
    if (fixed_) return true;
    return err <= o_.rtol;  // false for NaN; inf > rtol
  }

  void accept(double err) {
    if (done()) throw std::logic_error("Controller::accept: the run is done");
    if (!acceptable(err)) throw std::logic_error("Controller::accept: the error is above the tolerance");
    const Attempt a = next();
    t_ = a.t_new;
    dt2_ = dt1_;
    dt1_ = a.dt;
    k_ = a.ends_on_break ? 0 : a.since_restart + 1;
    if (a.ends_on_break || a.ends_on_save || a.ends_on_end) {
      anchor_ = a.t_new;
      j_ = 0;
    } else {
      ++j_;
    }
    ++accepted_;
    consecutive_ = 0;
    if (!fixed_) {
      const double f = err == 0.0 ? 2.0 : clip(0.9 * std::pow(o_.rtol / err, 1.0 / a.exponent), 0.5, 2.0);
      h_ = std::min(2.0 * a.dt, std::max(o_.min_step_s, std::min(o_.max_step_s, a.dt * f)));
    }
  }

  void reject(double err) {
    if (done()) throw std::logic_error("Controller::reject: the run is done");
    if (fixed_) throw std::logic_error("Controller::reject: fixed steps are never rejected");
    if (acceptable(err)) throw std::logic_error("Controller::reject: the error is acceptable");
    const Attempt a = next();
    const double factor = std::isfinite(err) ? clip(0.9 * std::pow(o_.rtol / err, 1.0 / a.exponent), 0.25, 0.9) : 0.25;
    retry(a.dt * factor);
  }

  void newton_failed(bool retry_step = true) {
    if (done()) throw std::logic_error("Controller::newton_failed: the run is done");
    ++newton_;
    if (fixed_ || !retry_step) {
      stop_ = StopReason::newton_failed;
      return;
    }
    retry(next().dt / 2.0);
  }

 private:
  static double clip(double x, double lo, double hi) { return std::min(hi, std::max(lo, x)); }
  static void sort_unique(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  }
  double next_stop() const {
    const std::vector<double>& s = (fixed_ && !uniform_) ? list_ : stops_;
    return *std::upper_bound(s.begin(), s.end(), t_);
  }
  void retry(double r) {
    ++rejected_;
    ++consecutive_;
    if (consecutive_ >= o_.rejection_limit) {
      stop_ = StopReason::rejection_limit;
      return;
    }
    if (r < o_.min_step_s) {
      stop_ = StopReason::step_underflow;
      return;
    }
    h_ = r;
  }

  ControllerOptions o_;
  std::vector<double> breaks_, saves_, stops_, list_;
  bool fixed_ = false, uniform_ = false;
  double t_ = 0.0, h_ = 0.0, dt1_ = 0.0, dt2_ = 0.0, anchor_ = 0.0;
  long long j_ = 0;
  int k_ = 0, accepted_ = 0, rejected_ = 0, newton_ = 0, consecutive_ = 0;
  StopReason stop_ = StopReason::none;
};

// ---------------------------------------------------------------------------------------------------- energy ledger

struct LedgerStep {
  int order = 1;
  double dt = 0.0;
  std::vector<double> work_end;
  std::vector<double> work_start;
  double work_increment = 0.0;
  double potential = 0.0;
  std::vector<double> power;
  double dissipation_increment = 0.0;
  double numerical_dissipation = 0.0;
  double source_rate = 0.0;
  double storage_rate = 0.0;
};

class Ledger {
 public:
  Ledger(std::size_t work_channels, std::size_t dissipation_channels, double initial_potential)
      : work_(work_channels, 0.0),
        diss_(dissipation_channels, 0.0),
        power_prev_(dissipation_channels, 0.0),
        g0_(initial_potential),
        g_(initial_potential) {}

  void step(const LedgerStep& s) {
    if (s.order != 1 && s.order != 2) throw std::invalid_argument("Ledger::step: the order must be 1 or 2");
    if (!(s.dt > 0.0)) throw std::invalid_argument("Ledger::step: dt must be > 0");
    if (s.work_end.size() != work_.size()) throw std::invalid_argument("Ledger::step: work_end has the wrong size");
    if (s.power.size() != diss_.size()) throw std::invalid_argument("Ledger::step: power has the wrong size");
    const bool has_start = s.work_start.size() == work_.size();
    if (!has_start && !(s.order == 1 && s.work_start.empty()))
      throw std::invalid_argument("Ledger::step: work_start has the wrong size");
    if (s.order == 2 && steps_ == 0) throw std::logic_error("Ledger::step: the first step must be of order 1");

    double residual, scale;
    double sum_work_end = 0.0, sum_power = 0.0;
    for (double w : s.work_end) sum_work_end += w;
    for (double p : s.power) sum_power += p;
    if (s.order == 1) {
      const double dg = s.potential - g_;
      residual = sum_work_end + s.work_increment - dg - s.dt * sum_power - s.dissipation_increment - s.numerical_dissipation;
      scale = std::max({std::fabs(s.work_increment), std::fabs(dg), std::fabs(s.dissipation_increment),
                        std::fabs(s.numerical_dissipation)});
      for (double w : s.work_end) scale = std::max(scale, std::fabs(w));
      for (double p : s.power) scale = std::max(scale, std::fabs(s.dt * p));
      for (std::size_t c = 0; c < work_.size(); ++c) work_[c] += s.work_end[c];
      for (std::size_t c = 0; c < diss_.size(); ++c) diss_[c] += s.dt * s.power[c];
      num_diss_ += s.numerical_dissipation;
    } else {
      residual = s.source_rate - s.storage_rate - sum_power;
      scale = std::max(std::fabs(s.source_rate), std::fabs(s.storage_rate));
      for (double p : s.power) scale = std::max(scale, std::fabs(p));
      for (std::size_t c = 0; c < work_.size(); ++c) work_[c] += (s.work_start[c] + s.work_end[c]) / 2.0;
      for (std::size_t c = 0; c < diss_.size(); ++c) diss_[c] += s.dt * (power_prev_[c] + s.power[c]) / 2.0;
    }
    work_inc_ += s.work_increment;
    diss_inc_ += s.dissipation_increment;
    power_prev_ = s.power;
    g_ = s.potential;
    last_ = scale == 0.0 ? 0.0 : std::fabs(residual) / scale;
    if (std::isnan(last_) || std::isnan(max_)) max_ = std::numeric_limits<double>::quiet_NaN();
    else max_ = std::max(max_, last_);
    ++steps_;
  }

  double work() const { return sum(work_) + work_inc_; }
  double work(std::size_t c) const { return work_.at(c); }
  double work_increments() const { return work_inc_; }
  double dissipation() const { return sum(diss_) + diss_inc_; }
  double dissipation(std::size_t c) const { return diss_.at(c); }
  double dissipation_increments() const { return diss_inc_; }
  double potential() const { return g_; }
  double potential_change() const { return g_ - g0_; }
  double numerical_dissipation() const { return num_diss_; }
  double energy_defect() const { return work() - potential_change() - dissipation(); }
  double energy_defect_fraction() const { return fraction(energy_defect()); }
  double numerical_dissipation_fraction() const { return fraction(num_diss_); }
  double balance_residual() const { return max_; }
  double last_balance_residual() const { return last_; }
  std::size_t steps() const { return steps_; }

 private:
  static double sum(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s;
  }
  double fraction(double x) const {
    const double s = std::max({std::fabs(work()), std::fabs(potential_change()), std::fabs(dissipation())});
    return s == 0.0 ? 0.0 : x / s;
  }

  std::vector<double> work_, diss_, power_prev_;
  double work_inc_ = 0.0, diss_inc_ = 0.0, num_diss_ = 0.0;
  double g0_, g_;
  double max_ = 0.0, last_ = 0.0;
  std::size_t steps_ = 0;
};

// ---------------------------------------------------------------------------------------------------- .npz writer

// IEEE 802.3 CRC-32, chainable: pass the previous result as `crc`.
inline std::uint32_t crc32(const void* data, std::size_t n, std::uint32_t crc = 0) {
  static const std::array<std::uint32_t, 256> table = [] {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
    return t;
  }();
  const unsigned char* p = static_cast<const unsigned char*>(data);
  std::uint32_t c = ~crc;
  for (std::size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
  return ~c;
}

struct NpyMember {
  enum class Type { f8, i8 };
  std::string name;
  std::vector<std::size_t> shape;
  Type type = Type::f8;
  std::vector<double> f8;
  std::vector<std::int64_t> i8;
  static NpyMember doubles(std::string name, std::vector<double> data) {
    NpyMember m;
    m.name = std::move(name);
    m.shape = {data.size()};
    m.type = Type::f8;
    m.f8 = std::move(data);
    return m;
  }
  static NpyMember ints(std::string name, std::vector<std::int64_t> data) {
    NpyMember m;
    m.name = std::move(name);
    m.shape = {data.size()};
    m.type = Type::i8;
    m.i8 = std::move(data);
    return m;
  }
};

namespace detail {
inline void put_le(std::string& out, std::uint64_t v, int bytes) {
  for (int i = 0; i < bytes; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
}
inline std::uint64_t double_bits(double x) {
  static_assert(sizeof(double) == 8, "double must be IEEE binary64");
  std::uint64_t b;
  std::memcpy(&b, &x, 8);
  return b;
}
// Printable ASCII (0x20 to 0x7E) without '/' and '\\'.
inline bool plain_name(const std::string& n) {
  for (unsigned char c : n)
    if (c < 0x20 || c > 0x7E || c == '/' || c == '\\') return false;
  return true;
}
// The number of elements of a shape; std::invalid_argument when it does not fit in size_t.
inline std::size_t element_count(const std::vector<std::size_t>& shape) {
  for (std::size_t d : shape)
    if (d == 0) return 0;
  std::size_t n = 1;
  for (std::size_t d : shape) {
    if (n > std::numeric_limits<std::size_t>::max() / d) throw std::invalid_argument("npy: the element count overflows");
    n *= d;
  }
  return n;
}
}  // namespace detail

inline std::string npy_bytes(const NpyMember& m) {
  const std::size_t count = detail::element_count(m.shape);
  const std::size_t have = m.type == NpyMember::Type::f8 ? m.f8.size() : m.i8.size();
  if (count != have) throw std::invalid_argument("npy_bytes: the shape does not match the data size");
  std::string shape = "(";
  for (std::size_t i = 0; i < m.shape.size(); ++i) {
    shape += std::to_string(m.shape[i]);
    if (m.shape.size() == 1) shape += ",";
    else if (i + 1 < m.shape.size()) shape += ", ";
  }
  shape += ")";
  std::string header = std::string("{'descr': '") + (m.type == NpyMember::Type::f8 ? "<f8" : "<i8") +
                       "', 'fortran_order': False, 'shape': " + shape + ", }";
  const std::size_t base = 10 + header.size() + 1;  // magic (6) + version (2) + length (2) + header + newline
  header.append((64 - base % 64) % 64, ' ');
  header.push_back('\n');
  std::string out;
  out.reserve(10 + header.size() + 8 * count);
  out += "\x93NUMPY";
  out.push_back('\x01');
  out.push_back('\x00');
  detail::put_le(out, header.size(), 2);
  out += header;
  if (m.type == NpyMember::Type::f8)
    for (double x : m.f8) detail::put_le(out, detail::double_bits(x), 8);
  else
    for (std::int64_t x : m.i8) detail::put_le(out, static_cast<std::uint64_t>(x), 8);
  return out;
}

// Stored (uncompressed), deterministic zip without zip64.
inline void write_npz(const std::string& file, const std::vector<NpyMember>& members) {
  std::set<std::string> seen;
  for (const NpyMember& m : members) {
    if (m.name.empty() || !detail::plain_name(m.name)) throw std::invalid_argument("write_npz: bad member name");
    if (!seen.insert(m.name).second) throw std::invalid_argument("write_npz: duplicate member name '" + m.name + "'");
    detail::element_count(m.shape);
    if (m.name.size() > 65531) throw std::length_error("write_npz: member name too long");
  }
  if (members.size() > 65535) throw std::length_error("write_npz: more than 65535 members");
  const std::uint64_t limit = 0xFFFFFFFFull;  // 2^32 - 1
  std::string out;
  struct Entry {
    std::string name;
    std::uint32_t crc;
    std::uint32_t size, offset;
  };
  std::vector<Entry> entries;
  for (const NpyMember& m : members) {
    const std::string data = npy_bytes(m);
    const std::string nm = m.name + ".npy";
    if (data.size() >= limit || out.size() >= limit) throw std::length_error("write_npz: member or offset too large");
    Entry e{nm, crc32(data.data(), data.size()), static_cast<std::uint32_t>(data.size()), static_cast<std::uint32_t>(out.size())};
    detail::put_le(out, 0x04034b50u, 4);
    detail::put_le(out, 20, 2);  // version needed
    detail::put_le(out, 0, 2);   // flags
    detail::put_le(out, 0, 2);   // method: stored
    detail::put_le(out, 0, 2);   // time
    detail::put_le(out, 0x0021, 2);  // date 1980-01-01
    detail::put_le(out, e.crc, 4);
    detail::put_le(out, e.size, 4);
    detail::put_le(out, e.size, 4);
    detail::put_le(out, nm.size(), 2);
    detail::put_le(out, 0, 2);  // extra
    out += nm;
    out += data;
    entries.push_back(e);
  }
  const std::uint64_t dir_offset = out.size();
  if (dir_offset >= limit) throw std::length_error("write_npz: archive too large");
  for (const Entry& e : entries) {
    detail::put_le(out, 0x02014b50u, 4);
    detail::put_le(out, 20, 2);  // version made by
    detail::put_le(out, 20, 2);  // version needed
    detail::put_le(out, 0, 2);
    detail::put_le(out, 0, 2);
    detail::put_le(out, 0, 2);
    detail::put_le(out, 0x0021, 2);
    detail::put_le(out, e.crc, 4);
    detail::put_le(out, e.size, 4);
    detail::put_le(out, e.size, 4);
    detail::put_le(out, e.name.size(), 2);
    detail::put_le(out, 0, 2);  // extra
    detail::put_le(out, 0, 2);  // comment
    detail::put_le(out, 0, 2);  // disk
    detail::put_le(out, 0, 2);  // internal attributes
    detail::put_le(out, 0, 4);  // external attributes
    detail::put_le(out, e.offset, 4);
    out += e.name;
  }
  const std::uint64_t dir_size = out.size() - dir_offset;
  detail::put_le(out, 0x06054b50u, 4);
  detail::put_le(out, 0, 2);
  detail::put_le(out, 0, 2);
  detail::put_le(out, entries.size(), 2);
  detail::put_le(out, entries.size(), 2);
  detail::put_le(out, dir_size, 4);
  detail::put_le(out, dir_offset, 4);
  detail::put_le(out, 0, 2);
  const std::string tmp = file + ".tmp";
  std::error_code ec;
  const auto fail = [&](const std::string& why) {
    std::filesystem::remove(tmp, ec);
    throw std::runtime_error("write_npz: " + why + " '" + file + "'");
  };
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) fail("cannot create");
    f.write(out.data(), static_cast<std::streamsize>(out.size()));
    f.flush();
    f.close();
    if (f.fail()) fail("cannot write");
  }
  std::filesystem::rename(tmp, file, ec);
  if (ec) fail("cannot rename onto");
}

// ---------------------------------------------------------------------------------------------------- series table

class Series {
 public:
  static constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
  static constexpr std::size_t npos = static_cast<std::size_t>(-1);
  struct Peak {
    double value = NaN;
    double t = NaN;
    std::size_t row = npos;
  };

  explicit Series(const std::string& time_path = "t_s") { add(time_path, "s"); }

  std::size_t column(const std::string& path, const std::string& unit) {
    if (rows() > 0) throw std::logic_error("Series::column: columns cannot be added after the first row");
    add(path, unit);
    return paths_.size() - 1;
  }
  void row(const std::vector<double>& values, bool keep = false) {
    if (values.size() != columns()) throw std::invalid_argument("Series::row: wrong number of values");
    for (std::size_t c = 0; c < values.size(); ++c) data_[c].push_back(values[c]);
    keep_.push_back(keep ? 1 : 0);
  }
  std::size_t rows() const { return keep_.size(); }
  std::size_t columns() const { return paths_.size(); }
  const std::string& path(std::size_t c) const { return paths_.at(c); }
  const std::string& unit(std::size_t c) const { return units_.at(c); }
  const std::vector<double>& values(std::size_t c) const { return data_.at(c); }
  std::size_t find(const std::string& path) const {
    for (std::size_t c = 0; c < paths_.size(); ++c)
      if (paths_[c] == path) return c;
    return npos;
  }
  bool kept(std::size_t row) const { return keep_.at(row) != 0; }

  std::size_t decimation(std::size_t max_rows) const { return plan(max_rows).first; }
  std::vector<std::size_t> decimated_rows(std::size_t max_rows) const { return plan(max_rows).second; }

  Peak peak(std::size_t c) const {
    const std::vector<double>& v = values(c);
    Peak p;
    for (std::size_t r = 0; r < v.size(); ++r) {
      if (std::isnan(v[r])) continue;
      if (p.row == npos || std::fabs(v[r]) > std::fabs(p.value)) {
        p.value = v[r];
        p.row = r;
      }
    }
    if (p.row != npos) p.t = data_[0][p.row];
    return p;
  }

  nlohmann::json values_json(std::size_t max_rows) const {
    const std::vector<std::size_t> rs = decimated_rows(max_rows);
    nlohmann::json j = nlohmann::json::object();
    for (std::size_t c = 0; c < columns(); ++c) {
      nlohmann::json a = nlohmann::json::array();
      for (std::size_t r : rs) a.push_back(finite_or_null(data_[c][r]));
      leaf(j, paths_[c]) = std::move(a);
    }
    return j;
  }
  nlohmann::json units_json() const {
    nlohmann::json j = nlohmann::json::object();
    for (std::size_t c = 0; c < columns(); ++c) leaf(j, paths_[c]) = units_[c];
    return j;
  }
  nlohmann::json peaks_json() const {
    nlohmann::json j = nlohmann::json::object();
    for (std::size_t c = 1; c < columns(); ++c) {
      const Peak p = peak(c);
      if (p.row == npos || !std::isfinite(p.value)) leaf(j, paths_[c]) = nullptr;
      else leaf(j, paths_[c]) = nlohmann::json{{"value", p.value}, {"t_s", finite_or_null(p.t)}};
    }
    return j;
  }
  void write_npz(const std::string& file) const {
    std::vector<NpyMember> m;
    for (std::size_t c = 0; c < columns(); ++c) m.push_back(NpyMember::doubles(paths_[c], data_[c]));
    axmp::transient::write_npz(file, m);
  }

 private:
  static nlohmann::json finite_or_null(double x) { return std::isfinite(x) ? nlohmann::json(x) : nlohmann::json(nullptr); }
  static nlohmann::json& leaf(nlohmann::json& root, const std::string& path) {
    nlohmann::json* node = &root;
    std::size_t start = 0;
    while (true) {
      const std::size_t dot = path.find('.', start);
      node = &(*node)[path.substr(start, dot == std::string::npos ? std::string::npos : dot - start)];
      if (dot == std::string::npos) return *node;
      start = dot + 1;
    }
  }
  static bool is_prefix(const std::string& a, const std::string& b) {  // a is a dot-prefix of b, a != b
    return b.size() > a.size() && b.compare(0, a.size(), a) == 0 && b[a.size()] == '.';
  }
  void add(const std::string& path, const std::string& unit) {
    if (path.empty() || path.front() == '.' || path.back() == '.' || path.find("..") != std::string::npos ||
        !detail::plain_name(path))
      throw std::invalid_argument("Series: bad column path '" + path + "'");
    for (const std::string& p : paths_)
      if (p == path || is_prefix(p, path) || is_prefix(path, p))
        throw std::invalid_argument("Series: column path '" + path + "' conflicts with '" + p + "'");
    paths_.push_back(path);
    units_.push_back(unit);
    data_.emplace_back();
  }
  std::pair<std::size_t, std::vector<std::size_t>> plan(std::size_t max_rows) const {
    if (max_rows < 2) throw std::invalid_argument("Series: the row cap must be >= 2");
    const std::size_t n = rows();
    std::vector<std::size_t> out;
    if (n <= max_rows) {
      for (std::size_t r = 0; r < n; ++r) out.push_back(r);
      return {1, out};
    }
    std::set<std::size_t> forced{0, n - 1};
    for (std::size_t r = 0; r < n; ++r)
      if (keep_[r]) forced.insert(r);
    const std::size_t room = max_rows > forced.size() ? max_rows - forced.size() : 1;
    const std::size_t k = (n + room - 1) / room;
    for (std::size_t r = 0; r < n; ++r)
      if (r % k == 0 || forced.count(r)) out.push_back(r);
    return {k, out};
  }

  std::vector<std::string> paths_, units_;
  std::vector<std::vector<double>> data_;
  std::vector<char> keep_;
};

}  // namespace axmp::transient
