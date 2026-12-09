#include "axionmultiphysics/materials.hpp"

#include "bh_laws.hpp"
#include "model_errors.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/units.hpp"

namespace axmp {

using units::mu0;

double BHLaw::nu(double B) const {
  if (B < 1e-12) return dHdB(0.0);
  return H(B) / B;
}

// Wherever every value of H and dH/dB it uses is finite, this is the safeguarded Newton iteration it always was (the
// same arithmetic, the same bits). A trial B where H is not finite is pulled back towards the last B where it was (the
// bracket by bisection towards its finite end, an iterate halfway back to the last finite iterate), so that a solution
// in the finite part of the law is still found; NaN when none is found there, when H stays below h for every finite B
// (the bracket would double for ever), and for an h that is not finite.
double BHLaw::B_of_H(double h) const {
  constexpr double inf = std::numeric_limits<double>::infinity();
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  if (h <= 0) return 0.0;
  if (!(h < inf)) return nan;
  double lo = 0, hi = std::max(h / dHdB(0.0), 1e-9);
  double bad = inf;  // the smallest B tried where H is not finite
  for (;;) {
    const double Hhi = H(hi);
    if (!std::isfinite(Hhi)) {
      bad = hi;
      hi = 0.5 * (lo + bad);
      if (!(bad - lo > 1e-15 * bad)) return nan;  // H is finite up to lo, below h, and not beyond: no finite solution
      continue;
    }
    if (!(Hhi < h)) break;
    lo = hi;
    hi *= 2;
    if (hi >= bad) {
      hi = 0.5 * (lo + bad);
      if (!(bad - lo > 1e-15 * bad)) return nan;
    }
    if (!(hi < inf)) return nan;  // H stays below h for every finite B
  }
  double B = 0.5 * (lo + hi);
  double last = lo;  // the last B where H was finite
  bool nonfinite = false, done = false;
  for (int it = 0; it < 200; ++it) {
    const double HB = H(B);
    if (!std::isfinite(HB)) {
      nonfinite = true;
      if (!(std::fabs(B - last) > 1e-15 * std::fabs(B))) break;
      B = 0.5 * (B + last);
      continue;
    }
    last = B;
    const double f = HB - h;
    if (f > 0) hi = B;
    else lo = B;
    if (std::fabs(f) <= 1e-13 * h || hi - lo <= 1e-15 * hi) {
      done = true;
      break;
    }
    double Bn = B - f / dHdB(B);
    B = (Bn > lo && Bn < hi) ? Bn : 0.5 * (lo + hi);
  }
  if (nonfinite && !done) return nan;
  return B;
}

double BHLaw::dnu_dB2(double B) const {
  // d(H/B)/d(B^2) = (H' - H/B) / (2 B^2); finite as B -> 0 for smooth laws.
  if (B < 1e-9) return 0.0;
  return (dHdB(B) - H(B) / B) / (2.0 * B * B);
}

// ---------------------------------------------------------------- vector interface
void LawUsage::merge(const LawUsage& other) {
  evaluations += other.evaluations;
  extrapolated += other.extrapolated;
  if (other.max_B_extrapolated > max_B_extrapolated) max_B_extrapolated = other.max_B_extrapolated;
}

void MagneticLaw::eval(const double B[3], double Bnorm, const LawContext& ctx, unsigned want,
                       MagneticLawPoint& out) const noexcept {
  out.extrapolated = false;
  evaluate(B, Bnorm, ctx, want, out);
  if (LawUsage* u = ctx.usage) {
    ++u->evaluations;
    if (out.extrapolated) {
      ++u->extrapolated;
      if (Bnorm > u->max_B_extrapolated) u->max_B_extrapolated = Bnorm;
    }
  }
}

// The composition of the 3D engines' pointwise kernels (flux, tangent, energy density without a background), in
// their operation order: H = B nu; dH/dB = nu I, then + (2 dnu/d(B^2) B_i) B_j; w = energy(|B|). |B| is the
// caller's, never recomputed.
void BHLaw::evaluate(const double B[3], double Bnorm, const LawContext& /*ctx*/, unsigned want,
                     MagneticLawPoint& out) const noexcept {
  out.extrapolated = Bnorm > range().B_max_T;
  if (want & (LawWant::H | LawWant::tangent)) {
    const double nu = this->nu(Bnorm);
    if (want & LawWant::H)
      for (int i = 0; i < 3; ++i) out.H[i] = B[i] * nu;
    if (want & LawWant::tangent) {
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out.dHdB[i][j] = 0.0;
      for (int i = 0; i < 3; ++i) out.dHdB[i][i] = nu;
      const double d2 = 2.0 * dnu_dB2(Bnorm);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out.dHdB[i][j] += d2 * B[i] * B[j];
    }
  }
  if (want & LawWant::energy) out.w = energy(Bnorm);
}

// ---------------------------------------------------------------- knee
double KneeBH::H(double B) const {
  if (B <= Bs_) return B / (mu0 * mur_);
  return Bs_ / (mu0 * mur_) + (B - Bs_) / mu0;
}
double KneeBH::dHdB(double B) const { return B <= Bs_ ? 1.0 / (mu0 * mur_) : 1.0 / mu0; }
double KneeBH::energy(double B) const {
  if (B <= Bs_) return 0.5 * B * B / (mu0 * mur_);
  double d = B - Bs_;
  return 0.5 * Bs_ * Bs_ / (mu0 * mur_) + Bs_ / (mu0 * mur_) * d + 0.5 * d * d / mu0;
}
LawRange KneeBH::range() const noexcept { return LawRange{}; }
LawReport KneeBH::report() const {
  LawReport r;
  r.kind = "knee";
  r.isotropic = true;
  r.symmetric_tangent = true;
  r.range = range();
  r.details = {{"form", "legacy"}, {"mu_r", mur_}, {"B_sat_T", Bs_}};
  return r;
}

// ---------------------------------------------------------------- table
TableBH::TableBH(std::vector<double> B, std::vector<double> H) : B_(std::move(B)), H_(std::move(H)) {
  if (B_.empty() || B_[0] != 0.0 || H_[0] != 0.0) {
    B_.insert(B_.begin(), 0.0);
    H_.insert(H_.begin(), 0.0);
  }
  const size_t n = B_.size();
  for (size_t i = 1; i < n; ++i) {
    AXMP_REQUIRE(B_[i] > B_[i - 1] && H_[i] > H_[i - 1], "B-H table must be strictly increasing");
  }
  // Fritsch-Carlson slopes dH/dB.
  std::vector<double> d(n - 1);
  for (size_t i = 0; i + 1 < n; ++i) d[i] = (H_[i + 1] - H_[i]) / (B_[i + 1] - B_[i]);
  m_.assign(n, 0.0);
  m_[0] = d[0];
  m_[n - 1] = d[n - 2];
  for (size_t i = 1; i + 1 < n; ++i) m_[i] = (d[i - 1] * d[i] <= 0) ? 0.0 : 0.5 * (d[i - 1] + d[i]);
  for (size_t i = 0; i + 1 < n; ++i) {
    double a = m_[i] / d[i], b = m_[i + 1] / d[i];
    double s = a * a + b * b;
    if (s > 9.0) {
      double t = 3.0 / std::sqrt(s);
      m_[i] = t * a * d[i];
      m_[i + 1] = t * b * d[i];
    }
  }
  // Cumulative energy at nodes (Simpson is exact for cubics).
  E_.assign(n, 0.0);
  for (size_t i = 0; i + 1 < n; ++i) {
    double bm = 0.5 * (B_[i] + B_[i + 1]);
    E_[i + 1] = E_[i] + (B_[i + 1] - B_[i]) / 6.0 * (H_[i] + 4.0 * this->H(bm) + H_[i + 1]);
  }
}

int TableBH::seg(double B) const {
  auto it = std::upper_bound(B_.begin(), B_.end(), B);
  int i = static_cast<int>(it - B_.begin()) - 1;
  return std::clamp(i, 0, static_cast<int>(B_.size()) - 2);
}

double TableBH::H(double B) const {
  if (B >= B_.back()) return H_.back() + (B - B_.back()) / mu0;
  int i = seg(B);
  double h = B_[i + 1] - B_[i], t = (B - B_[i]) / h;
  double h00 = (1 + 2 * t) * (1 - t) * (1 - t), h10 = t * (1 - t) * (1 - t);
  double h01 = t * t * (3 - 2 * t), h11 = t * t * (t - 1);
  return h00 * H_[i] + h10 * h * m_[i] + h01 * H_[i + 1] + h11 * h * m_[i + 1];
}

double TableBH::dHdB(double B) const {
  if (B >= B_.back()) return 1.0 / mu0;
  int i = seg(B);
  double h = B_[i + 1] - B_[i], t = (B - B_[i]) / h;
  double d00 = 6 * t * t - 6 * t, d10 = 3 * t * t - 4 * t + 1, d01 = -6 * t * t + 6 * t, d11 = 3 * t * t - 2 * t;
  return (d00 * H_[i] + d01 * H_[i + 1]) / h + d10 * m_[i] + d11 * m_[i + 1];
}

double TableBH::energy(double B) const {
  if (B >= B_.back()) {
    double d = B - B_.back();
    return E_.back() + H_.back() * d + 0.5 * d * d / mu0;
  }
  int i = seg(B);
  double bm = 0.5 * (B_[i] + B);
  return E_[i] + (B - B_[i]) / 6.0 * (H_[i] + 4.0 * H(bm) + H(B));
}

LawRange TableBH::range() const noexcept {
  LawRange r;
  r.B_max_T = B_.back();
  return r;
}

LawReport TableBH::report() const {
  LawReport r;
  r.kind = "table";
  r.isotropic = true;
  r.symmetric_tangent = true;
  r.range = range();
  r.details = {{"form", "legacy"},
               {"points", B_.size()},
               {"B_last_T", B_.back()},
               {"H_last_A_per_m", H_.back()},
               {"interpolation", "monotone piecewise-cubic Hermite (Fritsch-Carlson) through (0, 0)"},
               {"continuation", "linear beyond the last point, slope 1/mu0"}};
  return r;
}

// ---------------------------------------------------------------- the object table (magnetization against asinh(H/H*))
namespace {
int sgn(double x) { return (x > 0) - (x < 0); }
double pchip_edge(double h0, double h1, double m0, double m1) {
  double d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
  if (sgn(d) != sgn(m0)) d = 0.0;
  else if (sgn(m0) != sgn(m1) && std::fabs(d) > 3.0 * std::fabs(m0)) d = 3.0 * m0;
  return d;
}
std::vector<double> pchip_slopes(const std::vector<double>& x, const std::vector<double>& y) {
  const size_t n = x.size();
  std::vector<double> h(n - 1), d(n - 1), m(n, 0.0);
  for (size_t k = 0; k + 1 < n; ++k) {
    h[k] = x[k + 1] - x[k];
    d[k] = (y[k + 1] - y[k]) / h[k];
  }
  if (n == 2) return {d[0], d[0]};
  for (size_t k = 1; k + 1 < n; ++k) {
    if (sgn(d[k - 1]) != sgn(d[k]) || d[k] == 0.0 || d[k - 1] == 0.0) {
      m[k] = 0.0;
    } else {
      const double w1 = 2 * h[k] + h[k - 1], w2 = h[k] + 2 * h[k - 1];
      const double whmean = (w1 / d[k - 1] + w2 / d[k]) / (w1 + w2);
      m[k] = 1.0 / whmean;
    }
  }
  m[0] = pchip_edge(h[0], h[1], d[0], d[1]);
  m[n - 1] = pchip_edge(h[n - 2], h[n - 3], d[n - 2], d[n - 3]);
  return m;
}
double herm(double Ba, double Bb, double Ha, double Hb, double ga, double gb, double B) {
  const double h = Bb - Ba, t = (B - Ba) / h;
  const double h00 = (1 + 2 * t) * (1 - t) * (1 - t), h10 = t * (1 - t) * (1 - t);
  const double h01 = t * t * (3 - 2 * t), h11 = t * t * (t - 1);
  return h00 * Ha + h10 * h * ga + h01 * Hb + h11 * h * gb;
}
double dherm(double Ba, double Bb, double Ha, double Hb, double ga, double gb, double B) {
  const double h = Bb - Ba, t = (B - Ba) / h;
  const double d00 = 6 * t * t - 6 * t, d10 = 3 * t * t - 4 * t + 1, d01 = -6 * t * t + 6 * t, d11 = 3 * t * t - 2 * t;
  return (d00 * Ha + d01 * Hb) / h + d10 * ga + d11 * gb;
}
}  // namespace

double MagnetizationTableBH::P(double s) const {
  auto it = std::upper_bound(s_.begin(), s_.end(), s);
  int k = std::clamp(static_cast<int>(it - s_.begin()) - 1, 0, static_cast<int>(s_.size()) - 2);
  return herm(s_[k], s_[k + 1], M_[k], M_[k + 1], m_[k], m_[k + 1], s);
}
double MagnetizationTableBH::dP(double s) const {
  auto it = std::upper_bound(s_.begin(), s_.end(), s);
  int k = std::clamp(static_cast<int>(it - s_.begin()) - 1, 0, static_cast<int>(s_.size()) - 2);
  return dherm(s_[k], s_[k + 1], M_[k], M_[k + 1], m_[k], m_[k + 1], s);
}

MagnetizationTableBH::MagnetizationTableBH(const spec::BHCurve& c) {
  const double nu = 1.0 / mu0;
  const std::vector<double>& Hd = c.rows_H;
  const std::vector<double>& Md = c.rows_M;
  const size_t N = Hd.size() - 1;
  const double half = Md[N] / 2.0;
  size_t i = 1;
  while (i < N && !(Md[i] >= half)) ++i;
  Hs_ = Hd[i - 1] + (Hd[i] - Hd[i - 1]) * (half - Md[i - 1]) / (Md[i] - Md[i - 1]);
  s_.resize(N + 1);
  for (size_t k = 0; k <= N; ++k) s_[k] = std::asinh(Hd[k] / Hs_);
  M_ = Md;
  m_ = pchip_slopes(s_, M_);
  {  // the last node: the exponential-approach rule
    const double h1 = s_[N] - s_[N - 1], h2 = s_[N - 1] - s_[N - 2];
    const double d1 = (M_[N] - M_[N - 1]) / h1, d2 = (M_[N - 1] - M_[N - 2]) / h2;
    double mN;
    if (d1 <= 0) mN = 0.0;
    else if (d2 <= d1) mN = std::min(((2 * h1 + h2) * d1 - h1 * d2) / (h1 + h2), 3 * d1);
    else {
      const double k = std::log(d2 / d1) / (0.5 * (h1 + h2)), x = k * h1;
      mN = d1 * x / std::expm1(x);
    }
    m_[N] = mN;
  }
  struct Nd { double H, B, g, s; };
  auto node = [&](double h, double s, double Mv, double dp) {
    return Nd{h, mu0 * (h + Mv), 1.0 / (mu0 * (1.0 + dp / std::hypot(h, Hs_))), s};
  };
  B_.clear();
  H_.clear();
  g_.clear();
  Nd first = node(Hd[0], s_[0], Md[0], m_[0]);
  B_.push_back(first.B);
  H_.push_back(first.H);
  g_.push_back(first.g);
  std::function<void(const Nd&, const Nd&, int)> rec = [&](const Nd& a, const Nd& b, int depth) {
    const double h = b.B - a.B, D = (b.H - a.H) / h;
    const double A = 3 * a.g + 3 * b.g - 6 * D, Bq = -4 * a.g - 2 * b.g + 6 * D, C = a.g;
    double lo = std::min(a.g, b.g), hi = std::max(a.g, b.g);
    if (A != 0.0) {
      const double ts = -Bq / (2 * A);
      if (ts > 0 && ts < 1) {
        const double v = (A * ts + Bq) * ts + C;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
      }
    }
    const bool ok = lo >= 0.5 * std::min(a.g, b.g) && hi <= nu * (1 + 1e-12 + 16 * 2.22e-16 * b.B / (b.B - a.B));
    double dv = 0;
    for (double t : {0.25, 0.5, 0.75}) {
      const double sc = a.s + t * (b.s - a.s), Hc = Hs_ * std::sinh(sc), Bc = mu0 * (Hc + P(sc));
      dv = std::max(dv, std::fabs(herm(a.B, b.B, a.H, b.H, a.g, b.g, Bc) - Hc) / Hc);
    }
    if ((ok && dv <= 1e-8) || depth >= 30 || B_.size() > std::max<size_t>(100000, 64 * static_cast<size_t>(c.user_rows))) {
      if (!(ok && dv <= 1e-8)) resample_ok_ = false;
      maxdev_ = std::max(maxdev_, dv);
      B_.push_back(b.B);
      H_.push_back(b.H);
      g_.push_back(b.g);
      return;
    }
    const double sm = 0.5 * (a.s + b.s), Hm = Hs_ * std::sinh(sm);
    const Nd mid = node(Hm, sm, P(sm), dP(sm));
    rec(a, mid, depth + 1);
    rec(mid, b, depth + 1);
  };
  Nd prev = first;
  for (size_t k = 0; k < N; ++k) {
    Nd nxt = node(Hd[k + 1], s_[k + 1], Md[k + 1], m_[k + 1]);
    rec(prev, nxt, 0);
    prev = nxt;
  }
  nodes_ = static_cast<int>(B_.size());
  for (size_t k = 1; k <= N; ++k) rowB_.push_back(mu0 * (Hd[k] + Md[k]));
  BN_ = B_.back();
  HN_ = Hd[N];
  MN_ = Md[N];
  gN_ = g_.back();
  qN_ = m_[N] / std::hypot(HN_, Hs_);
  LB_ = BN_ - mu0 * (Hd[N - 1] + Md[N - 1]);
  tail_ = c.out_of_range == "approach_to_saturation";
  if (!tail_) {
    Be_ = BN_ + LB_;
    He_ = HN_ + 0.5 * (gN_ + nu) * LB_;
    B_.push_back(Be_);
    H_.push_back(He_);
    g_.push_back(nu);
  } else {
    if (c.Ms_A_m > 0) {
      const double u = 1.0 - MN_ / c.Ms_A_m, v = qN_ * HN_ / c.Ms_A_m;
      Ms_ = c.Ms_A_m;
      a_ = HN_ * (2.0 * u - v);
      b_ = HN_ * HN_ * (v - u);
    } else {
      const double H1 = Hd[N - 1], M1 = Md[N - 1];
      double A[3][4] = {{1.0, -1.0 / HN_, -1.0 / (HN_ * HN_), MN_},
                        {0.0, 1.0 / (HN_ * HN_), 2.0 / (HN_ * HN_ * HN_), qN_},
                        {1.0, -1.0 / H1, -1.0 / (H1 * H1), M1}};
      for (int col = 0; col < 3; ++col) {
        int piv = col;
        for (int r = col + 1; r < 3; ++r)
          if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
        for (int k = 0; k < 4; ++k) std::swap(A[col][k], A[piv][k]);
        for (int r = col + 1; r < 3; ++r) {
          const double f = A[r][col] / A[col][col];
          for (int k = col; k < 4; ++k) A[r][k] -= f * A[col][k];
        }
      }
      double x[3];
      for (int r = 2; r >= 0; --r) {
        double sum = A[r][3];
        for (int k = r + 1; k < 3; ++k) sum -= A[r][k] * x[k];
        x[r] = sum / A[r][r];
      }
      Ms_ = x[0];
      a_ = x[1] / x[0];
      b_ = x[2] / x[0];
    }
    tail_ok_ = Ms_ > MN_ && a_ >= 0.0;
  }
  E_.assign(B_.size(), 0.0);
  for (size_t k = 0; k + 1 < B_.size(); ++k) {
    const double h = B_[k + 1] - B_[k];
    E_[k + 1] = E_[k] + h * (H_[k] + H_[k + 1]) / 2 + h * h * (g_[k] - g_[k + 1]) / 12;
  }
  wN_ = tail_ ? E_.back() : E_[E_.size() - 2];
  wE_ = E_.back();
  for (size_t k = 0; k < N; ++k) {
    const double sm = 0.5 * (s_[k] + s_[k + 1]), Hm = Hs_ * std::sinh(sm);
    const double mc = 1.0 + dP(sm) / std::hypot(Hm, Hs_), mch = 1.0 + (Md[k + 1] - Md[k]) / (Hd[k + 1] - Hd[k]);
    spread_ = std::max(spread_, std::fabs(mc - mch) / mch);
  }
  const double mui = 1.0 / (mu0 * g_[0]);
  const double Jmax = mu0 * MN_;
  nlohmann::json cont;
  if (tail_)
    cont = {{"kind", "approach_to_saturation"}, {"Ms_A_m", Ms_}, {"Ms_source", c.Ms_A_m > 0 ? "given" : "fitted"},
            {"a_A_m", a_}, {"b_A2_m2", b_}};
  else
    cont = {{"kind", "saturation"}, {"J_continued_T", J_continued_T()}, {"B_blend_end_T", Be_}};
  nlohmann::json exceeded = nlohmann::json::array();
  if (Jmax > 4.0) exceeded.push_back("J_max_T");
  if (tail_ && mu0 * Ms_ > 4.0) exceeded.push_back("J_saturation_T");
  if (mui > 2e6) exceeded.push_back("mu_r_initial");
  const double lsl = qN_ * HN_ / MN_;
  nlohmann::json ends_ex = nlohmann::json::array();
  if (lsl > 0.05) ends_ex.push_back("log_slope_last");
  if (1.0 + qN_ > 10) ends_ex.push_back("mu_r_differential_last");
  details_ = {{"form", "object"}, {"input", c.input}, {"row_count", c.user_rows}, {"origin_added", c.origin_added},
              {"H_star_A_m", Hs_}, {"interpolation", "monotone_cubic"}, {"out_of_range", c.out_of_range},
              {"B_data_max_T", BN_}, {"H_data_max_A_m", HN_}, {"J_data_max_T", Jmax}, {"mu_r_initial", mui},
              {"mu_r_differential_last", 1.0 + qN_}, {"mu_r_differential_spread", spread_}, {"log_slope_last", lsl},
              {"mu_r_first_row", 1.0 + Md[1] / Hd[1]}, {"first_row_fraction", Md[1] / MN_},
              {"zero_initial_slope", m_[0] == 0.0},
              {"resampling", {{"nodes", nodes_}, {"max_deviation", maxdev_}, {"bound", 1e-8}, {"check_points_per_segment", 3}}},
              {"continuation", cont},
              {"checks", {{"below_vacuum", c.below_vacuum},
                          {"units_suspect", {{"result", exceeded.empty() ? "passed" : "warning"}, {"mu_r_initial", mui},
                                             {"J_max_T", Jmax}, {"J_saturation_T", tail_ ? nlohmann::json(mu0 * Ms_) : nlohmann::json(nullptr)},
                                             {"limits", {{"mu_r_initial", 2e6}, {"J_max_T", 4.0}}},
                                             {"exceeded", exceeded}}},
                          {"ends_before_saturation", {{"result", ends_ex.empty() ? "passed" : "warning"},
                                                      {"mu_r_differential_last", 1.0 + qN_}, {"log_slope_last", lsl},
                                                      {"limits", {{"mu_r_differential_last", 10}, {"log_slope_last", 0.05}}},
                                                      {"exceeded", ends_ex}}}}},
              {"curve", c.curve}, {"T_K", c.T_K > 0 ? nlohmann::json(c.T_K) : nlohmann::json(nullptr)},
              {"source", c.source}};
  if (c.at_T_K > 0) details_["at_T_K"] = c.at_T_K;
}

void MagnetizationTableBH::joints(std::vector<double>& B_T) const {
  B_T.insert(B_T.end(), rowB_.begin(), rowB_.end());
  if (!tail_) B_T.push_back(Be_);
}

bool MagnetizationTableBH::B_of_H_inside(double h, double& B) const {
  if (std::isnan(h)) {
    B = h;
    return true;
  }
  if (h <= 0) {
    B = 0.0;
    return true;
  }
  const bool beyond = tail_ ? h > H_.back() : h >= He_;
  if (beyond) {
    if (tail_) return false;
    B = Be_ + mu0 * (h - He_);
    return true;
  }
  const size_t nseg = B_.size() - 1;
  size_t k = static_cast<size_t>(std::upper_bound(H_.begin(), H_.end(), h) - H_.begin());
  k = k == 0 ? 0 : std::min(k - 1, nseg - 1);
  double lo = B_[k], hi = B_[k + 1];
  double x = lo + (hi - lo) * (h - H_[k]) / (H_[k + 1] - H_[k]);
  for (int it = 0; it < 100; ++it) {
    const double r = herm(B_[k], B_[k + 1], H_[k], H_[k + 1], g_[k], g_[k + 1], x) - h;
    if (r > 0) hi = x;
    else lo = x;
    if (std::fabs(r) <= 4 * 2.220446049250313e-16 * h || hi - lo <= 4 * 2.220446049250313e-16 * hi) break;
    const double d = dherm(B_[k], B_[k + 1], H_[k], H_[k + 1], g_[k], g_[k + 1], x);
    double xn = x - r / d;
    if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
    x = xn;
  }
  B = x;
  return true;
}

double MagnetizationTableBH::J_continued_T() const { return mu0 * (MN_ + 0.5 * (1.0 / mu0 - gN_) * LB_); }

int MagnetizationTableBH::seg(double B) const {
  auto it = std::upper_bound(B_.begin(), B_.end(), B);
  return std::clamp(static_cast<int>(it - B_.begin()) - 1, 0, static_cast<int>(B_.size()) - 2);
}

double MagnetizationTableBH::tail_H(double B) const {
  double lo = std::max(HN_, B / mu0 - Ms_), hi = B / mu0 - MN_;
  double h = hi;
  for (int it = 0; it < 100; ++it) {
    const double f = mu0 * (h + Mt(h)) - B;
    if (f > 0) hi = h;
    else lo = h;
    if (std::fabs(f) <= 4 * 2.2e-16 * B || hi - lo <= 4 * 2.2e-16 * hi) break;
    const double hn = h - f / (mu0 * (1.0 + dMt(h)));
    h = (hn > lo && hn < hi) ? hn : 0.5 * (lo + hi);
  }
  return h;
}

double MagnetizationTableBH::H(double B) const {
  if (std::isnan(B)) return B;
  if (B <= 0) return 0.0;
  if (tail_ && B > BN_) return tail_H(B);
  if (!tail_ && B >= Be_) return He_ + (B - Be_) / mu0;
  const int k = seg(B);
  return herm(B_[k], B_[k + 1], H_[k], H_[k + 1], g_[k], g_[k + 1], B);
}
double MagnetizationTableBH::dHdB(double B) const {
  if (std::isnan(B)) return B;
  if (B <= 0) return g_[0];
  if (tail_ && B > BN_) return 1.0 / (mu0 * (1.0 + dMt(tail_H(B))));
  if (!tail_ && B >= Be_) return 1.0 / mu0;
  const int k = seg(B);
  return dherm(B_[k], B_[k + 1], H_[k], H_[k + 1], g_[k], g_[k + 1], B);
}
double MagnetizationTableBH::energy(double B) const {
  if (std::isnan(B)) return B;
  if (B <= 0) return 0.0;
  if (tail_ && B > BN_) {
    const double h = tail_H(B);
    return wN_ + h * B - HN_ * BN_ -
           mu0 * (0.5 * (h * h - HN_ * HN_) + Ms_ * ((h - HN_) - a_ * std::log(h / HN_) + b_ * (1.0 / h - 1.0 / HN_)));
  }
  if (!tail_ && B >= Be_) {
    const double d = B - Be_;
    return wE_ + He_ * d + 0.5 * d * d / mu0;
  }
  const int k = seg(B);
  const double bm = 0.5 * (B_[k] + B);
  return E_[k] + (B - B_[k]) / 6.0 * (H_[k] + 4.0 * H(bm) + H(B));
}
LawRange MagnetizationTableBH::range() const noexcept {
  LawRange r;
  r.B_max_T = BN_;
  return r;
}
LawReport MagnetizationTableBH::report() const {
  LawReport r;
  r.kind = "table";
  r.isotropic = true;
  r.symmetric_tangent = true;
  r.range = range();
  r.details = details_;
  return r;
}

const std::vector<std::pair<std::string, nlohmann::json>>& magnetic_law_documents() {
  using nlohmann::json;
  static const json tanh = {{"law", "tanh"}, {"Ms_A_m", 1e6}, {"a_A_m", 100.0}};
  static const std::vector<std::pair<std::string, nlohmann::json>> docs = {
      {"table", {{"law", "table"}, {"H_A_m", {0.0, 100.0, 1000.0, 10000.0}}, {"B_T", {0.0, 0.5, 1.5, 1.9}}}},
      {"langevin", {{"law", "langevin"}, {"Ms_A_m", 1e6}, {"a_A_m", 100.0}}},
      {"brillouin", {{"law", "brillouin"}, {"Ms_A_m", 1e6}, {"a_A_m", 100.0}, {"J", 1.0}}},
      {"tanh", tanh},
      {"froehlich_kennelly", {{"law", "froehlich_kennelly"}, {"Ms_A_m", 1e6}, {"a_A_m", 100.0}}},
      {"arctan", {{"law", "arctan"}, {"Ms_A_m", 1e6}, {"a_A_m", 100.0}}},
      {"brauer", {{"law", "brauer"}, {"k1_m_H", 30.0}, {"k2_1_T2", 2.0}, {"k3_m_H", 120.0}}},
      {"marrocco", {{"law", "marrocco"}, {"alpha", 6.0}, {"tau", 1000.0}, {"c", 1.0}, {"epsilon", 2e-4}}},
      {"smooth_knee", {{"law", "smooth_knee"}, {"mu_r", 1000.0}, {"B_sat_T", 1.6}}},
      {"knee", {{"law", "knee"}, {"mu_r", 1000.0}, {"B_sat_T", 1.6}, {"allow_c0", true}}},
      {"expression", {{"law", "expression"}, {"of", {"B_mag"}}, {"gives", "H_A_m"}, {"expr", "800*B_mag"}, {"range", {{"B_mag", {0.0, 2.0}}}}}},
      {"temperature",
       {{"law", "temperature"}, {"at_T_K", 50.0},
        {"curves", {{{"law", "langevin"}, {"T_K", 4.2}, {"Ms_A_m", 1e6}, {"a_A_m", 100.0}},
                    {{"law", "langevin"}, {"T_K", 77.0}, {"Ms_A_m", 9e5}, {"a_A_m", 100.0}}}}}},
      {"effective", {{"law", "effective"}, {"method", "first_harmonic"}, {"sinusoidal", "H"}, {"of_law", tanh}, {"range", {{"B_mag", {0.0, 2.5}}}}}},
      // a plug-in parses without its library (nothing is loaded before a solve with plug-ins enabled); to build the law,
      // a test loads the knee plug-in that the C++ tests build (cpp/tests/plugins, libaxmp_test_law_knee.so)
      {"plugin", {{"law", "plugin"}, {"library", "libaxmp_test_law_knee.so"}, {"parameters", {{"mu_r", 1000.0}, {"B_sat_T", 1.6}}}}}};
  return docs;
}
std::vector<std::string> magnetic_law_kinds() {
  std::vector<std::string> k;
  for (const auto& d : magnetic_law_documents()) k.push_back(d.first);
  return k;
}

std::unique_ptr<BHLaw> make_bh(const spec::BHCurve& c) {
  if (c.kind == "plugin")
    throw Error("a magnetic-law plug-in has no built-in law: it is loaded by a solve with plug-ins enabled", c.where,
                "Solve with `axmp solve --allow-plugins` or `Design.solve(allow_plugins=True)`.",
                model::codes::law_plugin_not_allowed);
  if (c.law) return bhlaws::view(c.law);
  if (c.object) return std::make_unique<MagnetizationTableBH>(c);
  if (c.model == "table") return std::make_unique<TableBH>(c.B, c.H);
  return std::make_unique<KneeBH>(c.mu_r, c.B_sat);
}

std::shared_ptr<const MagneticLaw> make_law(const spec::BHCurve& c) {
  if (c.plugin) return c.plugin;
  if (c.kind == "plugin")
    throw Error("a magnetic-law plug-in is evaluated only after a solve with plug-ins enabled has loaded it", c.where,
                "Solve with `axmp solve --allow-plugins` or `Design.solve(allow_plugins=True)`.",
                model::codes::law_plugin_not_allowed);
  return std::shared_ptr<const MagneticLaw>(make_bh(c));
}

}  // namespace axmp
