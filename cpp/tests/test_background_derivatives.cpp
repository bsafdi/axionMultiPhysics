// BackgroundField's derivative and edge queries, and its unchanged evaluation:
//   1. psi() and B() are main's, bit for bit, for the Hermite and the bilinear grid schemes (with a scale), a uniform
//      background and none, at nodes, inside cells, on the axis, on and beyond the grid's edge (an oracle copied from
//      main's background.cpp below);
//   2. dB() (the gradient of B: dBr/dr, dBr/dz, dBz/dr, dBz/dz, i.e. the second derivatives of psi) reproduces a field
//      that the Hermite scheme represents exactly (psi a polynomial of degree <= 2 in u = r^2 and in z) to
//      round-off, on a non-uniform grid, on the axis included (the limits r -> 0);
//   3. dB() is the derivative of B() (central differences, inside cells) for the Hermite and bilinear schemes, and
//      the Hermite field is divergence-free (Br/r + dBr/dr + dBz/dz = 0);
//   4. on a smooth field (a softened dipole) sampled on grids of spacing h and h/2, dB() converges to the analytic
//      gradient;
//   5. the bilinear scheme's dB() is the derivative of its bilinear interpolant (exact for a linear field);
//   6. dB() is zero where B() is zero or constant (no background, a uniform one, outside the grid);
//   7. grid_box() and edge_distance(): the box of a grid, the signed distance to the cut (negative inside, zero on
//      it, positive outside); the side on the axis (r = 0) is not a cut; no edge for a uniform background or none.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "axionmultiphysics/background.hpp"
#include "axionmultiphysics/spec.hpp"

namespace {

int failures = 0, checks = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    if (failures < 40) std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  }
}
std::string num(double x) {
  char b[64];
  std::snprintf(b, sizeof b, "%.17g", x);
  return b;
}
bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// ---------------------------------------------------------------------------------------------------------------
// The oracle: main's BackgroundField (cpp/src/background.cpp at the merge base), copied verbatim apart from the class
// name. The evaluation of psi and B must not change in a single bit.
class LegacyBackground {
 public:
  explicit LegacyBackground(const axmp::spec::Background& b) {
    scale_ = b.scale;
    hermite_ = b.interpolation != "bilinear";
    if (b.type == "uniform") {
      type_ = 1;
      Bz0_ = b.Bz * b.scale;
    } else if (b.type == "grid") {
      type_ = 2;
      r_ = b.r;
      z_ = b.z;
      Br_ = b.Br;
      Bz_ = b.Bz_grid;
      for (auto& v : Br_) v *= scale_;
      for (auto& v : Bz_) v *= scale_;
      const size_t nr = r_.size(), nz = z_.size();
      auto at = [nr](size_t i, size_t j) { return j * nr + i; };
      u_.resize(nr);
      for (size_t i = 0; i < nr; ++i) u_[i] = r_[i] * r_[i];
      pr_.assign(nr * nz, 0.0);
      pz_.assign(nr * nz, 0.0);
      prz_.assign(nr * nz, 0.0);
      for (size_t j = 0; j < nz; ++j)
        for (size_t i = 0; i < nr; ++i) {
          pr_[at(i, j)] = 0.5 * Bz_[at(i, j)];
          pz_[at(i, j)] = -r_[i] * Br_[at(i, j)];
        }
      auto diff = [&](const std::vector<double>& f, size_t i, size_t j, int dir) {
        const std::vector<double>& x = dir == 0 ? u_ : z_;
        const size_t n = dir == 0 ? nr : nz, k = dir == 0 ? i : j;
        auto F = [&](size_t kk) { return dir == 0 ? f[at(kk, j)] : f[at(i, kk)]; };
        auto d3 = [&](size_t a, size_t b, size_t c, size_t at_k) {
          const double xa = x[a], xb = x[b], xc = x[c], xk = x[at_k];
          return F(a) * ((xk - xb) + (xk - xc)) / ((xa - xb) * (xa - xc)) +
                 F(b) * ((xk - xa) + (xk - xc)) / ((xb - xa) * (xb - xc)) +
                 F(c) * ((xk - xa) + (xk - xb)) / ((xc - xa) * (xc - xb));
        };
        if (n < 3) return (F(1) - F(0)) / (x[1] - x[0]);
        if (k == 0) return d3(0, 1, 2, 0);
        if (k == n - 1) return d3(n - 3, n - 2, n - 1, n - 1);
        return d3(k - 1, k, k + 1, k);
      };
      for (size_t j = 0; j < nz; ++j)
        for (size_t i = 0; i < nr; ++i) prz_[at(i, j)] = 0.5 * (diff(pr_, i, j, 1) + diff(pz_, i, j, 0));
      psi_.assign(nr * nz, 0.0);
      for (size_t j = 0; j < nz; ++j)
        for (size_t i = 1; i < nr; ++i) {
          double inc;
          if (hermite_) {
            const double h = u_[i] - u_[i - 1], f0 = pr_[at(i - 1, j)], f1 = pr_[at(i, j)];
            inc = 0.5 * h * (f0 + f1) + h * h / 12.0 * (diff(pr_, i - 1, j, 0) - diff(pr_, i, j, 0));
          } else {
            const double a = Bz_[at(i - 1, j)] * r_[i - 1], c = Bz_[at(i, j)] * r_[i];
            inc = 0.5 * (a + c) * (r_[i] - r_[i - 1]);
          }
          psi_[at(i, j)] = psi_[at(i - 1, j)] + inc;
        }
    }
  }
  bool inside(double r, double z) const {
    if (type_ != 2) return true;
    return r >= r_.front() && r <= r_.back() && z >= z_.front() && z <= z_.back();
  }
  double psi(double r, double z) const {
    if (type_ == 1) return 0.5 * Bz0_ * r * r;
    if (type_ != 2 || !inside(r, z)) return 0.0;
    if (hermite_) {
      double p, pu, pz;
      hermite(r, z, p, pu, pz);
      return p;
    }
    int i, j;
    double tr, tz;
    locate(r, z, i, j, tr, tz);
    const size_t nr = r_.size();
    double r0 = r_[i] * r_[i], r1 = r_[i + 1] * r_[i + 1];
    double ts = (r1 > r0) ? (r * r - r0) / (r1 - r0) : tr;
    ts = std::clamp(ts, 0.0, 1.0);
    auto P = [&](int ii, int jj) { return psi_[jj * nr + ii]; };
    return (1 - tz) * ((1 - ts) * P(i, j) + ts * P(i + 1, j)) + tz * ((1 - ts) * P(i, j + 1) + ts * P(i + 1, j + 1));
  }
  void B(double r, double z, double& Br, double& Bz) const {
    Br = Bz = 0;
    if (type_ == 1) {
      Bz = Bz0_;
      return;
    }
    if (type_ != 2 || !inside(r, z)) return;
    if (hermite_) {
      double p, pu, pz;
      hermite(r, z, p, pu, pz);
      Bz = 2 * pu;
      Br = r > 0 ? -pz / r : 0.0;
      return;
    }
    int i, j;
    double tr, tz;
    locate(r, z, i, j, tr, tz);
    const size_t nr = r_.size();
    auto bil = [&](const std::vector<double>& g) {
      return (1 - tz) * ((1 - tr) * g[j * nr + i] + tr * g[j * nr + i + 1]) +
             tz * ((1 - tr) * g[(j + 1) * nr + i] + tr * g[(j + 1) * nr + i + 1]);
    };
    Br = bil(Br_);
    Bz = bil(Bz_);
  }

 private:
  int type_ = 0;
  bool hermite_ = true;
  double Bz0_ = 0, scale_ = 1;
  std::vector<double> r_, z_, Br_, Bz_, psi_;
  std::vector<double> u_;
  std::vector<double> pr_, pz_, prz_;
  void locate(double r, double z, int& i, int& j, double& tr, double& tz) const {
    const int nr = static_cast<int>(r_.size()), nz = static_cast<int>(z_.size());
    r = std::clamp(r, r_.front(), r_.back());
    z = std::clamp(z, z_.front(), z_.back());
    i = std::clamp(static_cast<int>(std::upper_bound(r_.begin(), r_.end(), r) - r_.begin()) - 1, 0, nr - 2);
    j = std::clamp(static_cast<int>(std::upper_bound(z_.begin(), z_.end(), z) - z_.begin()) - 1, 0, nz - 2);
    tr = (r - r_[i]) / (r_[i + 1] - r_[i]);
    tz = (z - z_[j]) / (z_[j + 1] - z_[j]);
  }
  void hermite(double r, double z, double& p, double& p_u, double& p_z) const {
    const int nr = static_cast<int>(r_.size()), nz = static_cast<int>(z_.size());
    const double u = std::clamp(r * r, u_.front(), u_.back());
    z = std::clamp(z, z_.front(), z_.back());
    const int i = std::clamp(static_cast<int>(std::upper_bound(u_.begin(), u_.end(), u) - u_.begin()) - 1, 0, nr - 2);
    const int j = std::clamp(static_cast<int>(std::upper_bound(z_.begin(), z_.end(), z) - z_.begin()) - 1, 0, nz - 2);
    const double hu = u_[i + 1] - u_[i], hz = z_[j + 1] - z_[j];
    const double t = (u - u_[i]) / hu, s = (z - z_[j]) / hz;
    auto basis = [](double x, double v[4], double d[4]) {
      v[0] = 2 * x * x * x - 3 * x * x + 1;
      v[1] = -2 * x * x * x + 3 * x * x;
      v[2] = x * x * x - 2 * x * x + x;
      v[3] = x * x * x - x * x;
      d[0] = 6 * x * x - 6 * x;
      d[1] = -6 * x * x + 6 * x;
      d[2] = 3 * x * x - 4 * x + 1;
      d[3] = 3 * x * x - 2 * x;
    };
    double vu[4], du[4], vz[4], dz[4];
    basis(t, vu, du);
    basis(s, vz, dz);
    p = p_u = p_z = 0;
    for (int a = 0; a < 2; ++a)
      for (int c = 0; c < 2; ++c) {
        const size_t n = static_cast<size_t>(j + c) * nr + (i + a);
        const double cv = psi_[n], cu = pr_[n] * hu, cz = pz_[n] * hz, cuz = prz_[n] * hu * hz;
        auto term = [&](const double* fu, const double* fz) {
          return cv * fu[a] * fz[c] + cu * fu[2 + a] * fz[c] + cz * fu[a] * fz[2 + c] + cuz * fu[2 + a] * fz[2 + c];
        };
        p += term(vu, vz);
        p_u += term(du, vz) / hu;
        p_z += term(vu, dz) / hz;
      }
  }
};

// ---------------------------------------------------------------------------------------------------------------
// Grids sampled from analytic fields.
struct Field {
  // B and its gradient at (r, z)
  virtual void eval(double r, double z, double& Br, double& Bz) const = 0;
  virtual void grad(double r, double z, double g[4]) const = 0;  // dBr/dr, dBr/dz, dBz/dr, dBz/dz
  virtual ~Field() = default;
};

// psi(u, z) = a u + b u^2 + c u z + d u z^2 + e u^2 z, u = r^2: degree <= 2 in u and in z, so every nodal datum of the
// Hermite scheme (psi by the corrected trapezoid rule, psi_uz by three-point differences) is exact and the bicubic
// patch reproduces psi. Bz = 2 psi_u, Br = -psi_z / r.
struct Poly : Field {
  double a = 0.7, b = -0.9, c = 0.4, d = -0.6, e = 1.3;
  void eval(double r, double z, double& Br, double& Bz) const override {
    const double u = r * r;
    Bz = 2 * (a + 2 * b * u + c * z + d * z * z + 2 * e * u * z);
    Br = -r * (c + 2 * d * z + e * u);
  }
  void grad(double r, double z, double g[4]) const override {
    const double u = r * r;
    g[0] = -c - 2 * d * z - 3 * e * u;
    g[1] = -2 * d * r;
    g[2] = 8 * r * (b + e * z);
    g[3] = 2 * (c + 2 * d * z + 2 * e * u);
  }
};

// a softened dipole, psi = m r^2 / D^{3/2}, D = r^2 + (z - z0)^2 + a^2 (as in test_background_exterior.cpp)
struct Dipole : Field {
  double m = 0.02, a = 0.08, z0 = 0.05;
  void eval(double r, double z, double& Br, double& Bz) const override {
    const double dz = z - z0, D = r * r + dz * dz + a * a;
    Bz = m * (2.0 * std::pow(D, -1.5) - 3.0 * r * r * std::pow(D, -2.5));
    Br = 3.0 * m * r * dz * std::pow(D, -2.5);
  }
  void grad(double r, double z, double g[4]) const override {
    const double dz = z - z0, D = r * r + dz * dz + a * a;
    const double D25 = std::pow(D, -2.5), D35 = std::pow(D, -3.5);
    // Br = 3 m r dz D^-5/2
    g[0] = 3 * m * dz * (D25 - 5.0 * r * r * D35);
    g[1] = 3 * m * r * (D25 - 5.0 * dz * dz * D35);
    // Bz = m (2 D^-3/2 - 3 r^2 D^-5/2)
    g[2] = m * (-6.0 * r * D25 - 6.0 * r * D25 + 15.0 * r * r * r * D35);
    g[3] = m * (-6.0 * dz * D25 + 15.0 * r * r * dz * D35);
  }
};

axmp::spec::Background sample(const Field& f, const std::vector<double>& r, const std::vector<double>& z,
                              const std::string& interp, double scale = 1.0) {
  axmp::spec::Background b;
  b.type = "grid";
  b.interpolation = interp;
  b.scale = scale;
  b.r = r;
  b.z = z;
  for (double zz : z)
    for (double rr : r) {
      double Br, Bz;
      f.eval(rr, zz, Br, Bz);
      b.Br.push_back(Br);
      b.Bz_grid.push_back(Bz);
    }
  return b;
}

std::vector<double> lin(double a, double b, int n) {
  std::vector<double> v(n);
  for (int i = 0; i < n; ++i) v[i] = a + (b - a) * i / (n - 1);
  v[n - 1] = b;
  return v;
}
std::vector<double> stretched(double a, double b, int n) {  // a non-uniform grid
  std::vector<double> v(n);
  for (int i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / (n - 1);
    v[i] = a + (b - a) * (0.6 * t + 0.4 * t * t);
  }
  v[n - 1] = b;
  return v;
}

void grad_of(const axmp::BackgroundField& bf, double r, double z, double g[4]) {
  bf.dB(r, z, g[0], g[1], g[2], g[3]);
}

// ---------------------------------------------------------------------------------------------------------------
void test_evaluation_unchanged() {
  Dipole dip;
  std::vector<axmp::spec::Background> bgs;
  bgs.push_back(sample(dip, stretched(0.0, 0.3, 13), stretched(-0.2, 0.25, 17), "hermite", 1.0));
  bgs.push_back(sample(dip, stretched(0.0, 0.3, 13), stretched(-0.2, 0.25, 17), "hermite", -2.5));
  bgs.push_back(sample(dip, lin(0.02, 0.3, 9), lin(-0.2, 0.25, 11), "hermite", 1.0));  // a grid off the axis
  bgs.push_back(sample(dip, stretched(0.0, 0.3, 13), stretched(-0.2, 0.25, 17), "bilinear", 0.7));
  bgs.push_back(sample(dip, lin(0.0, 0.3, 3), lin(-0.2, 0.25, 3), "hermite", 1.0));  // the smallest grid
  axmp::spec::Background uni;
  uni.type = "uniform";
  uni.Bz = 0.37;
  uni.scale = 1.5;
  bgs.push_back(uni);
  bgs.push_back(axmp::spec::Background());  // none
  std::mt19937_64 g(7);
  std::uniform_real_distribution<double> R(-0.05, 0.4), Z(-0.3, 0.35);
  int k = 0;
  for (const auto& b : bgs) {
    const axmp::BackgroundField bf(b);
    const LegacyBackground old(b);
    std::vector<std::pair<double, double>> pts;
    for (int n = 0; n < 3000; ++n) pts.push_back({std::max(R(g), 0.0), Z(g)});
    for (double r : b.r)
      for (double z : b.z) pts.push_back({r, z});  // nodes
    for (double z : {-0.2, 0.0, 0.25}) pts.push_back({0.0, z});
    pts.push_back({0.3, 0.25});
    pts.push_back({0.3000001, 0.1});
    for (auto [r, z] : pts) {
      double Br, Bz, oBr, oBz;
      bf.B(r, z, Br, Bz);
      old.B(r, z, oBr, oBz);
      const std::string at = "background " + std::to_string(k) + " at (" + num(r) + ", " + num(z) + ")";
      check(same_bits(Br, oBr) && same_bits(Bz, oBz), "B() is main's, bit for bit: " + at);
      check(same_bits(bf.psi(r, z), old.psi(r, z)), "psi() is main's, bit for bit: " + at);
      check(bf.inside(r, z) == old.inside(r, z), "inside() is main's: " + at);
    }
    ++k;
  }
}

void test_exact_polynomial() {
  Poly P;
  const std::vector<double> r = stretched(0.0, 0.4, 9), z = stretched(-0.3, 0.2, 8);
  const axmp::BackgroundField bf(sample(P, r, z, "hermite"));
  std::mt19937_64 g(11);
  std::uniform_real_distribution<double> R(0.0, 0.4), Z(-0.3, 0.2);
  std::vector<std::pair<double, double>> pts;
  for (int n = 0; n < 2000; ++n) pts.push_back({R(g), Z(g)});
  for (double zz : {-0.3, -0.1, 0.0, 0.2}) pts.push_back({0.0, zz});  // the axis
  for (double zz : {-0.1, 0.13}) pts.push_back({1e-9, zz});
  for (double rr : r) pts.push_back({rr, 0.05});  // on cell lines
  for (auto [rr, zz] : pts) {
    double Br, Bz, eBr, eBz, gr[4], ge[4];
    bf.B(rr, zz, Br, Bz);
    P.eval(rr, zz, eBr, eBz);
    grad_of(bf, rr, zz, gr);
    P.grad(rr, zz, ge);
    const std::string at = "(" + num(rr) + ", " + num(zz) + ")";
    check(std::fabs(Br - eBr) <= 1e-12 && std::fabs(Bz - eBz) <= 1e-12,
          "the Hermite scheme reproduces the polynomial field (the premise of this test): " + at);
    const char* name[4] = {"dBr/dr", "dBr/dz", "dBz/dr", "dBz/dz"};
    for (int i = 0; i < 4; ++i)
      check(std::isfinite(gr[i]) && std::fabs(gr[i] - ge[i]) <= 1e-10,
            std::string(name[i]) + " of the Hermite scheme is exact for the polynomial field: " + at + " got " +
                num(gr[i]) + " want " + num(ge[i]));
    if (rr > 1e-3) {
      const double div = Br / rr + gr[0] + gr[3];
      check(std::fabs(div) <= 1e-9, "the Hermite field is divergence-free: " + at + " div " + num(div));
    }
  }
  // a scale multiplies the gradient too
  const axmp::BackgroundField b2(sample(P, r, z, "hermite", -3.0));
  double g1[4], g2[4];
  grad_of(bf, 0.21, -0.07, g1);
  grad_of(b2, 0.21, -0.07, g2);
  for (int i = 0; i < 4; ++i) check(std::fabs(g2[i] + 3.0 * g1[i]) <= 1e-12 * (1 + std::fabs(g1[i])), "dB() carries the scale");
}

void test_fd_consistency(const std::string& interp) {
  Dipole dip;
  const std::vector<double> r = stretched(0.0, 0.3, 25), z = stretched(-0.2, 0.25, 31);
  const axmp::BackgroundField bf(sample(dip, r, z, interp));
  std::mt19937_64 g(13);
  int used = 0;
  for (int n = 0; n < 3000 && used < 600; ++n) {
    // a point inside a cell, at least 1e-3 of its width from the cell's lines (the gradient jumps across them)
    const int i = static_cast<int>(g() % (r.size() - 1)), j = static_cast<int>(g() % (z.size() - 1));
    std::uniform_real_distribution<double> T(0.02, 0.98);
    double rr = r[i] + T(g) * (r[i + 1] - r[i]), zz = z[j] + T(g) * (z[j + 1] - z[j]);
    if (interp == "hermite") {  // Hermite cells are cells in u = r^2: keep inside one
      const double u = r[i] * r[i] + T(g) * (r[i + 1] * r[i + 1] - r[i] * r[i]);
      rr = std::sqrt(u);
    }
    const double hr = 1e-4 * (r[i + 1] - r[i]), hz = 1e-4 * (z[j + 1] - z[j]);
    double Bp[2], Bm[2], Cp[2], Cm[2], gr[4];
    bf.B(rr + hr, zz, Bp[0], Bp[1]);
    bf.B(rr - hr, zz, Bm[0], Bm[1]);
    bf.B(rr, zz + hz, Cp[0], Cp[1]);
    bf.B(rr, zz - hz, Cm[0], Cm[1]);
    grad_of(bf, rr, zz, gr);
    const double fd[4] = {(Bp[0] - Bm[0]) / (2 * hr), (Cp[0] - Cm[0]) / (2 * hz), (Bp[1] - Bm[1]) / (2 * hr),
                          (Cp[1] - Cm[1]) / (2 * hz)};
    double sc = 0;
    for (double x : gr) sc = std::max(sc, std::fabs(x));
    ++used;
    for (int k = 0; k < 4; ++k)
      check(std::fabs(fd[k] - gr[k]) <= 1e-6 * sc + 1e-9, interp + ": dB() is the derivative of B() at (" + num(rr) +
                                                              ", " + num(zz) + ") component " + std::to_string(k) +
                                                              ": fd " + num(fd[k]) + " dB " + num(gr[k]));
  }
  check(used >= 600, interp + ": enough points");
}

double grad_error(const Field& f, int nr, int nz) {
  const std::vector<double> r = lin(0.0, 0.3, nr), z = lin(-0.2, 0.25, nz);
  const axmp::BackgroundField bf(sample(f, r, z, "hermite"));
  double err = 0, ref = 0;
  for (int a = 0; a < 40; ++a)
    for (int b = 0; b < 40; ++b) {
      const double rr = 0.01 + 0.27 * (a + 0.37) / 40, zz = -0.18 + 0.41 * (b + 0.61) / 40;
      double g1[4], g2[4];
      grad_of(bf, rr, zz, g1);
      f.grad(rr, zz, g2);
      for (int k = 0; k < 4; ++k) {
        err = std::max(err, std::fabs(g1[k] - g2[k]));
        ref = std::max(ref, std::fabs(g2[k]));
      }
    }
  return err / ref;
}

void test_convergence() {
  Dipole dip;
  const double e1 = grad_error(dip, 31, 46), e2 = grad_error(dip, 61, 91), e3 = grad_error(dip, 121, 181);
  std::printf("dipole: max relative error of dB() on grids h, h/2, h/4: %.3e %.3e %.3e (orders %.2f %.2f)\n", e1, e2, e3,
              std::log2(e1 / e2), std::log2(e2 / e3));
  check(e1 / e2 > 2.8 && e2 / e3 > 2.8, "dB() converges at least at order 1.5 under grid refinement");
  // measured 5.8e-4 (gcc 13, x86-64); the bound is ten times that
  check(e3 < 6e-3, "dB() of a 121 x 181 Hermite grid is within 6e-3 of the dipole's gradient");
}

void test_bilinear_exact() {
  // a linear field (not divergence-free; the bilinear scheme does not need one): dB is its constant gradient
  struct Linear : Field {
    void eval(double r, double z, double& Br, double& Bz) const override {
      Br = 0.3 + 1.7 * r - 0.8 * z;
      Bz = -0.2 + 0.9 * r + 2.3 * z;
    }
    void grad(double, double, double g[4]) const override {
      g[0] = 1.7;
      g[1] = -0.8;
      g[2] = 0.9;
      g[3] = 2.3;
    }
  } L;
  const axmp::BackgroundField bf(sample(L, stretched(0.0, 0.3, 7), stretched(-0.2, 0.25, 6), "bilinear", 2.0));
  std::mt19937_64 g(17);
  std::uniform_real_distribution<double> R(0.0, 0.3), Z(-0.2, 0.25);
  for (int n = 0; n < 500; ++n) {
    const double rr = R(g), zz = Z(g);
    double gr[4], ge[4];
    grad_of(bf, rr, zz, gr);
    L.grad(rr, zz, ge);
    for (int k = 0; k < 4; ++k)
      check(std::fabs(gr[k] - 2.0 * ge[k]) <= 1e-11, "bilinear: dB() is the gradient of the interpolant at (" + num(rr) +
                                                        ", " + num(zz) + ")");
  }
}

void test_zero_where_constant() {
  axmp::spec::Background uni;
  uni.type = "uniform";
  uni.Bz = 1.3;
  const axmp::BackgroundField none, u(uni);
  Dipole dip;
  const axmp::BackgroundField grid(sample(dip, lin(0.0, 0.3, 13), lin(-0.2, 0.25, 17), "hermite"));
  const axmp::BackgroundField bil(sample(dip, lin(0.0, 0.3, 13), lin(-0.2, 0.25, 17), "bilinear"));
  for (auto [r, z] : std::vector<std::pair<double, double>>{{0.0, 0.0}, {0.1, -0.1}, {0.5, 0.0}, {0.1, 0.4}, {0.31, -0.21}}) {
    double g[4];
    grad_of(none, r, z, g);
    check(g[0] == 0 && g[1] == 0 && g[2] == 0 && g[3] == 0, "no background: dB() is zero");
    grad_of(u, r, z, g);
    check(g[0] == 0 && g[1] == 0 && g[2] == 0 && g[3] == 0, "uniform background: dB() is zero");
    if (!grid.inside(r, z)) {
      grad_of(grid, r, z, g);
      check(g[0] == 0 && g[1] == 0 && g[2] == 0 && g[3] == 0, "outside a Hermite grid: dB() is zero");
      grad_of(bil, r, z, g);
      check(g[0] == 0 && g[1] == 0 && g[2] == 0 && g[3] == 0, "outside a bilinear grid: dB() is zero");
    }
  }
}

void test_edge() {
  Dipole dip;
  const axmp::BackgroundField on_axis(sample(dip, lin(0.0, 0.5, 11), lin(-0.3, 0.4, 15), "hermite"));
  const axmp::BackgroundField off_axis(sample(dip, lin(0.1, 0.5, 9), lin(-0.3, 0.4, 15), "bilinear"));
  double a, b, c, d;
  check(on_axis.grid_box(a, b, c, d) && a == 0.0 && b == 0.5 && c == -0.3 && d == 0.4, "grid_box() of a grid on the axis");
  check(off_axis.grid_box(a, b, c, d) && a == 0.1 && b == 0.5 && c == -0.3 && d == 0.4, "grid_box() of a grid off the axis");
  auto near = [](double x, double y) { return std::fabs(x - y) <= 1e-15; };
  struct Case {
    const axmp::BackgroundField* f;
    double r, z, want;
    const char* what;
  };
  const Case cases[] = {
      {&on_axis, 0.0, 0.0, -0.3, "on the axis, inside: the axis is not a cut (nearest cut z = -0.3)"},
      {&on_axis, 0.05, 0.3, -0.1, "inside, nearest cut z = 0.4"},
      {&on_axis, 0.45, 0.0, -0.05, "inside, nearest cut r = 0.5"},
      {&on_axis, 0.01, 0.39, -0.01, "inside near the axis: z = 0.4 is nearer than any cut (the axis is none)"},
      {&on_axis, 0.5, 0.1, 0.0, "on the cut r = 0.5"},
      {&on_axis, 0.2, -0.3, 0.0, "on the cut z = -0.3"},
      {&on_axis, 0.6, 0.1, 0.1, "outside, beyond r = 0.5"},
      {&on_axis, 0.2, 0.7, 0.3, "outside, beyond z = 0.4"},
      {&on_axis, 0.8, 0.8, 0.5, "outside, beyond a corner (0.3, 0.4 away: 0.5)"},
      {&on_axis, 0.0, -0.5, 0.2, "outside on the axis, below the grid"},
      {&off_axis, 0.12, 0.0, -0.02, "inside, nearest cut r = 0.1 (a grid off the axis cuts there)"},
      {&off_axis, 0.05, 0.0, 0.05, "outside, between the axis and the grid"},
      {&off_axis, 0.0, 0.0, 0.1, "on the axis, outside a grid that starts at r = 0.1"},
      {&off_axis, 0.1, 0.2, 0.0, "on the cut r = 0.1"},
  };
  for (const Case& k : cases) {
    const double got = k.f->edge_distance(k.r, k.z);
    check(near(got, k.want), std::string("edge_distance: ") + k.what + ": got " + num(got) + " want " + num(k.want));
    check((got <= 0) == k.f->inside(k.r, k.z), std::string("edge_distance <= 0 exactly where inside(): ") + k.what);
  }
  axmp::spec::Background uni;
  uni.type = "uniform";
  uni.Bz = 1.0;
  const axmp::BackgroundField none, u(uni);
  check(!none.grid_box(a, b, c, d) && !u.grid_box(a, b, c, d), "no grid box for a uniform background or none");
  for (auto [r, z] : std::vector<std::pair<double, double>>{{0.0, 0.0}, {3.0, -7.0}}) {
    check(none.edge_distance(r, z) == -std::numeric_limits<double>::infinity(), "no background: no edge");
    check(u.edge_distance(r, z) == -std::numeric_limits<double>::infinity(), "uniform background: no edge");
  }
  // a grid's distance is 1-Lipschitz and sign-consistent at random points
  std::mt19937_64 g(19);
  std::uniform_real_distribution<double> R(0.0, 0.8), Z(-0.6, 0.7);
  for (int n = 0; n < 2000; ++n) {
    const double r = R(g), z = Z(g), r2 = R(g), z2 = Z(g);
    const double d1 = on_axis.edge_distance(r, z), d2 = on_axis.edge_distance(r2, z2);
    check(std::fabs(d1 - d2) <= std::hypot(r - r2, z - z2) + 1e-15, "edge_distance is 1-Lipschitz");
    check((d1 <= 0) == on_axis.inside(r, z), "edge_distance sign matches inside()");
  }
}

}  // namespace

int main() {
  test_evaluation_unchanged();
  test_exact_polynomial();
  test_fd_consistency("hermite");
  test_fd_consistency("bilinear");
  test_convergence();
  test_bilinear_exact();
  test_zero_where_constant();
  test_edge();
  std::printf("background derivatives and edge: %d checks, %d failed\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
