#include "axionmultiphysics/background.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "axionmultiphysics/core.hpp"
#include "axionmultiphysics/units.hpp"
#include "background_terms.hpp"
#include "model_errors.hpp"

namespace axmp {

namespace {

// the distance (m) at which a dipole's field is clamped: unreachable (a dipole inside the meshed domain is refused)
constexpr double kDipoleClamp = 1e-12;

double dot3(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
void cross3(const double a[3], const double b[3], double c[3]) {
  c[0] = a[1] * b[2] - a[2] * b[1];
  c[1] = a[2] * b[0] - a[0] * b[2];
  c[2] = a[0] * b[1] - a[1] * b[0];
}
double norm3(const double a[3]) { return std::sqrt(dot3(a, a)); }
void unit3(const double a[3], double u[3]) {
  const double n = norm3(a);
  for (int k = 0; k < 3; ++k) u[k] = n > 0 ? a[k] / n : 0.0;
}
// a unit vector normal to the unit vector e
void normal_to(const double e[3], double n[3]) {
  const double t[3] = {std::fabs(e[0]) < 0.9 ? 1.0 : 0.0, std::fabs(e[0]) < 0.9 ? 0.0 : 1.0, 0.0};
  double c[3];
  cross3(e, t, c);
  unit3(c, n);
}
// "On the axis" and "along z" (docs/design_format.md, "General background kinds"), exact after normalization: a point
// within 1e-12 of max(1 m, |p|) of the z axis, a unit direction with transverse components within 1e-12.
bool on_z_axis(const double p[3]) {
  const double tol = 1e-12 * std::max(1.0, norm3(p));
  return std::fabs(p[0]) <= tol && std::fabs(p[1]) <= tol;
}
bool along_z(const double e[3]) { return std::fabs(e[0]) <= 1e-12 && std::fabs(e[1]) <= 1e-12; }

// The background component tangential to the nearest cut side of an (r, z) grid at (r, z), on the edge itself (the r
// side carries B_z, the z sides B_r; the axis side is not a cut). The same rule as the engines' legacy scan.
double rz_tangential_at_edge(const BackgroundField& g, double r, double z) {
  double r_lo = 0, r_hi = 0, z_lo = 0, z_hi = 0;
  if (!g.grid_box(r_lo, r_hi, z_lo, z_hi)) return 0.0;
  r = std::clamp(r, r_lo, r_hi);
  z = std::clamp(z, z_lo, z_hi);
  double best = r_hi - r;
  int side = 0;  // 0: r = r_hi, 1: z = z_hi, 2: z = z_lo, 3: r = r_lo
  if (z_hi - z < best) best = z_hi - z, side = 1;
  if (z - z_lo < best) best = z - z_lo, side = 2;
  if (r_lo > 0 && r - r_lo < best) side = 3;
  double br = 0, bz = 0;
  if (side == 0 || side == 3) {
    g.B(side == 0 ? r_hi : r_lo, z, br, bz);
    return std::fabs(bz);
  }
  g.B(r, side == 1 ? z_hi : z_lo, br, bz);
  return std::fabs(br);
}

// A term of a background off the default path, from its parsed block; `outer` is the scale of the enclosing sum (1
// otherwise) and `outer_psi` its psi flag.
std::shared_ptr<const BackgroundField::Term> make_term(const spec::Background& t, double outer, bool outer_psi) {
  auto T = std::make_shared<BackgroundField::Term>();
  T->path = t.path;
  T->s = outer * t.scale;
  T->psi = t.psi && outer_psi;
  for (int k = 0; k < 3; ++k) T->c[k] = t.center[k];
  if (t.type == "uniform") {
    T->kind = BackgroundField::Term::Uniform;
    double e[3];
    unit3(t.axis, e);
    for (int k = 0; k < 3; ++k) T->B0[k] = T->s * (t.has_B ? t.B[k] : t.Bz * e[k]);
    if (norm3(T->B0) > 0) unit3(T->B0, T->e3);
    T->center_given = t.has_center;
  } else if (t.type == "grid") {
    T->kind = BackgroundField::Term::Grid;
    unit3(t.axis, T->e3);
    spec::Background g;
    g.type = "grid";
    g.r = t.r;
    g.z = t.z;
    g.Br = t.Br;
    g.Bz_grid = t.Bz_grid;
    g.scale = T->s;
    g.interpolation = t.interpolation;
    T->grid = std::make_shared<BackgroundField>(g);
    T->center_given = t.has_center;
  } else if (t.type == "loop") {
    T->kind = BackgroundField::Term::Loop;
    unit3(t.axis, T->e3);
    T->a = t.radius;
    T->I = T->s * t.ampere_turns;
  } else if (t.type == "dipole") {
    T->kind = BackgroundField::Term::Dipole;
    for (int k = 0; k < 3; ++k) T->m[k] = T->s * t.moment[k];
    unit3(t.moment, T->e3);
  } else if (t.type == "grid_A") {
    T->kind = BackgroundField::Term::GridA;
    auto g = std::make_shared<bgsrc::GridA>();
    g->ax[0].build(t.x);
    g->ax[1].build(t.y);
    g->ax[2].build(t.z);
    g->A[0] = t.Ax;
    g->A[1] = t.Ay;
    g->A[2] = t.Az;
    for (int d = 0; d < 3; ++d)
      for (size_t i = 1; i < g->ax[d].x.size(); ++i) g->h_max = std::max(g->h_max, g->ax[d].x[i] - g->ax[d].x[i - 1]);
    T->ga = g;
    T->free_space = t.gauge == "free_space";
  } else {
    throw Error("background type must be 'uniform', 'grid', 'loop', 'dipole', 'grid_A' or 'sum'", t.path + "/type");
  }
  return T;
}

}  // namespace

void cylindrical_gradient(const double rh[3], const double e3[3], double rho, double br, double dbr_dr, double dbr_dz,
                          double dbz_dr, double dbz_dz, double G[9]) {
  // B = B_rho rho^ + B_z e3: grad B = dBr/drho rho^ rho^T + (B_rho/rho) phi^ phi^T + dBr/dz rho^ e3^T
  // + dBz/drho e3 rho^T + dBz/dz e3 e3^T (G[3 i + j] = dB_i/dx_j); on the axis B_rho/rho -> dBr/drho and
  // rho^ rho^T + phi^ phi^T = I - e3 e3^T.
  double ph[3];
  cross3(e3, rh, ph);
  const double bor = rho > 0 ? br / rho : dbr_dr;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      G[3 * i + j] = dbr_dr * rh[i] * rh[j] + bor * ph[i] * ph[j] + dbr_dz * rh[i] * e3[j] + dbz_dr * e3[i] * rh[j] +
                     dbz_dz * e3[i] * e3[j];
}

BackgroundField::BackgroundField(const spec::Background& b) {
  if (!b.type.empty() && !b.legacy()) {
    type_ = 3;
    scale_ = b.scale;
    if (b.type == "sum") {
      for (const spec::Background& t : b.terms) terms_.push_back(make_term(t, b.scale, b.psi));
    } else {
      terms_.push_back(make_term(b, 1.0, true));
    }
    axi_z_ = std::all_of(terms_.begin(), terms_.end(), [](const auto& t) { return t->axisymmetric_about_z(); });
    return;
  }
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
    // Hermite data in (u = r^2, z): psi is analytic in u near the axis (psi = B0 u/2 + O(u^2)).
    //   psi_u = Bz/2,  psi_z = -r Br,  psi_uz from finite differences.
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
    // finite-difference derivative of a nodal array along u (dir 0) or z (dir 1), second order
    auto diff = [&](const std::vector<double>& f, size_t i, size_t j, int dir) {
      const std::vector<double>& x = dir == 0 ? u_ : z_;
      const size_t n = dir == 0 ? nr : nz, k = dir == 0 ? i : j;
      auto F = [&](size_t kk) { return dir == 0 ? f[at(kk, j)] : f[at(i, kk)]; };
      auto d3 = [&](size_t a, size_t b, size_t c, size_t at_k) {  // derivative of the parabola through a, b, c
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
    // mixed derivative: average of d(Bz/2)/dz and -d(r Br)/du (equal for a divergence-free field)
    for (size_t j = 0; j < nz; ++j)
      for (size_t i = 0; i < nr; ++i) prz_[at(i, j)] = 0.5 * (diff(pr_, i, j, 1) + diff(pz_, i, j, 0));
    // nodal psi: psi(0, z) = 0 and psi = int (Bz/2) du along each row (cubic Hermite quadrature with
    // end slopes; the legacy scheme uses the trapezoid rule in r)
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

bool BackgroundField::inside(double r, double z) const {
  if (type_ == 3) {
    const double x[3] = {r, 0.0, z};
    return !has_grid() || edge_distance(x) <= 0;
  }
  if (type_ != 2) return true;
  return r >= r_.front() && r <= r_.back() && z >= z_.front() && z <= z_.back();
}

void BackgroundField::locate(double r, double z, int& i, int& j, double& tr, double& tz) const {
  const int nr = static_cast<int>(r_.size()), nz = static_cast<int>(z_.size());
  r = std::clamp(r, r_.front(), r_.back());
  z = std::clamp(z, z_.front(), z_.back());
  i = std::clamp(static_cast<int>(std::upper_bound(r_.begin(), r_.end(), r) - r_.begin()) - 1, 0, nr - 2);
  j = std::clamp(static_cast<int>(std::upper_bound(z_.begin(), z_.end(), z) - z_.begin()) - 1, 0, nz - 2);
  tr = (r - r_[i]) / (r_[i + 1] - r_[i]);
  tz = (z - z_[j]) / (z_[j + 1] - z_[j]);
}

void BackgroundField::hermite(double r, double z, double& p, double& p_u, double& p_z) const {
  const int nr = static_cast<int>(r_.size()), nz = static_cast<int>(z_.size());
  const double u = std::clamp(r * r, u_.front(), u_.back());
  z = std::clamp(z, z_.front(), z_.back());
  const int i = std::clamp(static_cast<int>(std::upper_bound(u_.begin(), u_.end(), u) - u_.begin()) - 1, 0, nr - 2);
  const int j = std::clamp(static_cast<int>(std::upper_bound(z_.begin(), z_.end(), z) - z_.begin()) - 1, 0, nz - 2);
  const double hu = u_[i + 1] - u_[i], hz = z_[j + 1] - z_[j];
  const double t = (u - u_[i]) / hu, s = (z - z_[j]) / hz;
  // cubic Hermite basis on [0, 1]: values at node 0/1 (H0, H1), slopes at node 0/1 (G0, G1)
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

void BackgroundField::hermite_second(double r, double z, double& p_z, double& p_uu, double& p_uz, double& p_zz) const {
  // the cell of hermite()
  const int nr = static_cast<int>(r_.size()), nz = static_cast<int>(z_.size());
  const double u = std::clamp(r * r, u_.front(), u_.back());
  z = std::clamp(z, z_.front(), z_.back());
  const int i = std::clamp(static_cast<int>(std::upper_bound(u_.begin(), u_.end(), u) - u_.begin()) - 1, 0, nr - 2);
  const int j = std::clamp(static_cast<int>(std::upper_bound(z_.begin(), z_.end(), z) - z_.begin()) - 1, 0, nz - 2);
  const double hu = u_[i + 1] - u_[i], hz = z_[j + 1] - z_[j];
  const double t = (u - u_[i]) / hu, s = (z - z_[j]) / hz;
  // the cubic Hermite basis of hermite() (values H0, H1, slopes G0, G1 at nodes 0/1): first and second derivatives
  auto basis = [](double x, double v[4], double d[4], double dd[4]) {
    v[0] = 2 * x * x * x - 3 * x * x + 1;
    v[1] = -2 * x * x * x + 3 * x * x;
    v[2] = x * x * x - 2 * x * x + x;
    v[3] = x * x * x - x * x;
    d[0] = 6 * x * x - 6 * x;
    d[1] = -6 * x * x + 6 * x;
    d[2] = 3 * x * x - 4 * x + 1;
    d[3] = 3 * x * x - 2 * x;
    dd[0] = 12 * x - 6;
    dd[1] = -12 * x + 6;
    dd[2] = 6 * x - 4;
    dd[3] = 6 * x - 2;
  };
  double vu[4], du[4], ddu[4], vz[4], dz[4], ddz[4];
  basis(t, vu, du, ddu);
  basis(s, vz, dz, ddz);
  p_z = p_uu = p_uz = p_zz = 0;
  for (int a = 0; a < 2; ++a)
    for (int c = 0; c < 2; ++c) {
      const size_t n = static_cast<size_t>(j + c) * nr + (i + a);
      const double cv = psi_[n], cu = pr_[n] * hu, cz = pz_[n] * hz, cuz = prz_[n] * hu * hz;
      auto term = [&](const double* fu, const double* fz) {
        return cv * fu[a] * fz[c] + cu * fu[2 + a] * fz[c] + cz * fu[a] * fz[2 + c] + cuz * fu[2 + a] * fz[2 + c];
      };
      p_z += term(vu, dz) / hz;
      p_uu += term(ddu, vz) / (hu * hu);
      p_uz += term(du, dz) / (hu * hz);
      p_zz += term(vu, ddz) / (hz * hz);
    }
}

void BackgroundField::dB(double r, double z, double& dBr_dr, double& dBr_dz, double& dBz_dr, double& dBz_dz) const {
  dBr_dr = dBr_dz = dBz_dr = dBz_dz = 0;
  if (type_ == 3) {  // the meridional plane y = 0 of the 3D gradient (axisymmetric about z: B_r = B_x there)
    const double x[3] = {r, 0.0, z};
    double G[9];
    gradB(x, G);
    dBr_dr = G[0];
    dBr_dz = G[2];
    dBz_dr = G[6];
    dBz_dz = G[8];
    return;
  }
  if (type_ != 2 || !inside(r, z)) return;
  if (hermite_) {
    // Bz = 2 psi_u, Br = -psi_z / r with u = r^2 (d/dr = 2 r d/du):
    //   dBz/dz = 2 psi_uz, dBz/dr = 4 r psi_uu, dBr/dz = -psi_zz / r, dBr/dr = -2 psi_uz + psi_z / r^2.
    // On the axis psi_z = psi_uz u + O(u^2) (psi and psi_z vanish there), so dBr/dr -> -psi_uz, and dBr/dz, dBz/dr -> 0.
    double pz, puu, puz, pzz;
    hermite_second(r, z, pz, puu, puz, pzz);
    dBz_dz = 2 * puz;
    if (r > 0) {
      dBz_dr = 4 * r * puu;
      dBr_dz = -pzz / r;
      dBr_dr = -2 * puz + pz / (r * r);
    } else {
      dBr_dr = -puz;
    }
    return;
  }
  // the gradient of the bilinear interpolant of B() in the cell that locate() picks
  int i, j;
  double tr, tz;
  locate(r, z, i, j, tr, tz);
  const size_t nr = r_.size();
  const double hr = r_[i + 1] - r_[i], hz = z_[j + 1] - z_[j];
  auto grad = [&](const std::vector<double>& g, double& d_r, double& d_z) {
    const double g00 = g[j * nr + i], g10 = g[j * nr + i + 1], g01 = g[(j + 1) * nr + i], g11 = g[(j + 1) * nr + i + 1];
    d_r = ((1 - tz) * (g10 - g00) + tz * (g11 - g01)) / hr;
    d_z = ((1 - tr) * (g01 - g00) + tr * (g11 - g10)) / hz;
  };
  grad(Br_, dBr_dr, dBr_dz);
  grad(Bz_, dBz_dr, dBz_dz);
}

bool BackgroundField::grid_box(double& r_lo, double& r_hi, double& z_lo, double& z_hi) const {
  if (type_ == 3) {  // an (r, z) grid term about the z axis (shifted along it)
    const int k = grid_term();
    if (k < 0 || !axi_z_ || terms_[k]->kind != Term::Grid) return false;
    if (!terms_[k]->grid->grid_box(r_lo, r_hi, z_lo, z_hi)) return false;
    z_lo += terms_[k]->c[2];
    z_hi += terms_[k]->c[2];
    return true;
  }
  if (type_ != 2) return false;
  r_lo = r_.front();
  r_hi = r_.back();
  z_lo = z_.front();
  z_hi = z_.back();
  return true;
}

double BackgroundField::edge_distance(double r, double z) const {
  if (type_ == 3) {
    const double x[3] = {r, 0.0, z};
    return edge_distance(x);
  }
  if (type_ != 2) return -std::numeric_limits<double>::infinity();
  const double r_lo = r_.front(), r_hi = r_.back(), z_lo = z_.front(), z_hi = z_.back();
  if (inside(r, z)) {
    double d = std::min({r_hi - r, z - z_lo, z_hi - z});
    if (r_lo > 0) d = std::min(d, r - r_lo);  // a grid that starts on the axis is not cut there
    return d > 0 ? -d : 0.0;
  }
  const double dr = std::max({r_lo - r, 0.0, r - r_hi}), dz = std::max({z_lo - z, 0.0, z - z_hi});
  return std::hypot(dr, dz);
}

double BackgroundField::psi(double r, double z) const {
  if (type_ == 3) {  // r A_phi in the meridional plane y = 0 (A_phi = A_y there)
    const double x[3] = {r, 0.0, z};
    double b[3], a[3];
    eval(x, b, a);
    return r * a[1];
  }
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
  // legacy: bilinear in (r^2, z)
  double r0 = r_[i] * r_[i], r1 = r_[i + 1] * r_[i + 1];
  double ts = (r1 > r0) ? (r * r - r0) / (r1 - r0) : tr;
  ts = std::clamp(ts, 0.0, 1.0);
  auto P = [&](int ii, int jj) { return psi_[jj * nr + ii]; };
  return (1 - tz) * ((1 - ts) * P(i, j) + ts * P(i + 1, j)) + tz * ((1 - ts) * P(i, j + 1) + ts * P(i + 1, j + 1));
}

void BackgroundField::B(double r, double z, double& Br, double& Bz) const {
  Br = Bz = 0;
  if (type_ == 3) {
    const double x[3] = {r, 0.0, z};
    double b[3];
    eval(x, b, nullptr);
    Br = b[0];
    Bz = b[2];
    return;
  }
  if (type_ == 1) {
    Bz = Bz0_;
    return;
  }
  if (type_ != 2 || !inside(r, z)) return;
  if (hermite_) {
    // Bz = (1/r) d psi/dr = 2 d psi/du, Br = -(1/r) d psi/dz (psi_z = O(r^2) near the axis): continuous,
    // divergence-free and consistent with psi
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


// ------------------------------------------------------------------------------------------------ general terms
void BackgroundField::Term::frame(const double x[3], double& zp, double rv[3], double& rho) const {
  const double d[3] = {x[0] - c[0], x[1] - c[1], x[2] - c[2]};
  zp = dot3(d, e3);
  for (int k = 0; k < 3; ++k) rv[k] = d[k] - zp * e3[k];
  rho = norm3(rv);
}

void BackgroundField::Term::eval(const double x[3], double B[3], double* A) const {
  for (int k = 0; k < 3; ++k) {
    B[k] = 0;
    if (A) A[k] = 0;
  }
  switch (kind) {
    case Uniform: {  // A = B x (x - c)/2, the potential of a magnet axisymmetric about the line through c along B
      for (int k = 0; k < 3; ++k) B[k] = B0[k];
      if (A) {
        const double d[3] = {x[0] - c[0], x[1] - c[1], x[2] - c[2]};
        cross3(B0, d, A);
        for (int k = 0; k < 3; ++k) A[k] *= 0.5;
      }
      return;
    }
    case Grid:
    case Loop: {  // B = B_rho rho^ + B_z e3, A = (psi / rho) phi^ = (psi / rho^2) e3 x rho_vec
      double zp, rv[3], rho, psi = 0, br = 0, bz = 0;
      frame(x, zp, rv, rho);
      if (kind == Grid) {
        grid->B(rho, zp, br, bz);
        if (A) psi = grid->psi(rho, zp);
      } else {
        bgsrc::loop_meridional(a, I, rho, zp, psi, br, bz);
      }
      for (int k = 0; k < 3; ++k) B[k] = bz * e3[k] + (rho > 0 ? br * rv[k] / rho : 0.0);
      if (A && rho > 0) {
        cross3(e3, rv, A);
        for (int k = 0; k < 3; ++k) A[k] *= psi / (rho * rho);
      }
      return;
    }
    case Dipole: {  // Jackson 5.56 and 5.55: B = mu0/(4 pi) [3 (m . r^) r^ - m] / r^3, A = mu0/(4 pi) m x r / r^3
      const double r[3] = {x[0] - c[0], x[1] - c[1], x[2] - c[2]};
      const double rn = std::max(norm3(r), kDipoleClamp), k0 = units::mu0 / (4.0 * bgsrc::kPi);
      const double r3 = rn * rn * rn, mr = dot3(m, r);
      for (int k = 0; k < 3; ++k) B[k] = k0 * (3.0 * mr * r[k] / (rn * rn) - m[k]) / r3;
      if (A) {
        cross3(m, r, A);
        for (int k = 0; k < 3; ++k) A[k] *= k0 / r3;
      }
      return;
    }
    case GridA: {  // B = curl of the C1 tricubic interpolant of A
      double a3[3], J[9];
      if (!ga->eval(x, a3, J, nullptr)) return;
      B[0] = s * (J[7] - J[5]);
      B[1] = s * (J[2] - J[6]);
      B[2] = s * (J[3] - J[1]);
      if (A)
        for (int k = 0; k < 3; ++k) A[k] = s * a3[k];
      return;
    }
  }
}

double BackgroundField::Term::source_distance(const double x[3]) const {
  if (kind == Loop) {
    double zp, rv[3], rho;
    frame(x, zp, rv, rho);
    return std::hypot(rho - a, zp);
  }
  if (kind == Dipole) {
    const double d[3] = {x[0] - c[0], x[1] - c[1], x[2] - c[2]};
    return norm3(d);
  }
  return std::numeric_limits<double>::infinity();
}

void BackgroundField::Term::gradB(const double x[3], double G[9]) const {
  for (int k = 0; k < 9; ++k) G[k] = 0;
  switch (kind) {
    case Uniform:
      return;
    case Grid: {
      double zp, rv[3], rho, rh[3];
      frame(x, zp, rv, rho);
      if (rho > 0) {
        for (int k = 0; k < 3; ++k) rh[k] = rv[k] / rho;
      } else {
        normal_to(e3, rh);
      }
      double br, bz, a1, a2, a3, a4;
      grid->B(rho, zp, br, bz);
      grid->dB(rho, zp, a1, a2, a3, a4);
      cylindrical_gradient(rh, e3, rho, br, a1, a2, a3, a4, G);
      return;
    }
    case Loop: {
      // fourth-order central differences of the closed form, step 1e-3 of the distance to the wire (truncation
      // 1e-12, round-off 1e-13 relative)
      const double h = 1e-3 * std::max(source_distance(x), 1e-9 * a);
      for (int j = 0; j < 3; ++j) {
        double xp[3] = {x[0], x[1], x[2]}, b1[3], b2[3], b3[3], b4[3];
        xp[j] = x[j] + h;
        eval(xp, b1, nullptr);
        xp[j] = x[j] - h;
        eval(xp, b2, nullptr);
        xp[j] = x[j] + 2 * h;
        eval(xp, b3, nullptr);
        xp[j] = x[j] - 2 * h;
        eval(xp, b4, nullptr);
        for (int i = 0; i < 3; ++i) G[3 * i + j] = (8.0 * (b1[i] - b2[i]) - (b3[i] - b4[i])) / (12.0 * h);
      }
      return;
    }
    case Dipole: {
      // dB_ij = 3 mu0/(4 pi r^4) [m_i r^_j + m_j r^_i + (m . r^)(delta_ij - 5 r^_i r^_j)]
      const double r[3] = {x[0] - c[0], x[1] - c[1], x[2] - c[2]};
      const double rn = std::max(norm3(r), kDipoleClamp);
      const double u[3] = {r[0] / rn, r[1] / rn, r[2] / rn}, mu = dot3(m, u);
      const double f = 3.0 * units::mu0 / (4.0 * bgsrc::kPi * rn * rn * rn * rn);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          G[3 * i + j] = f * (m[i] * u[j] + m[j] * u[i] + mu * ((i == j ? 1.0 : 0.0) - 5.0 * u[i] * u[j]));
      return;
    }
    case GridA: {  // second derivatives of the interpolant (one-sided across the faces of cells)
      double a3[3], J[9], H[27];
      if (!ga->eval(x, a3, J, H)) return;
      auto h = [&](int comp, int j, int l) { return H[9 * comp + 3 * j + l]; };
      for (int l = 0; l < 3; ++l) {
        G[0 * 3 + l] = s * (h(2, 1, l) - h(1, 2, l));
        G[1 * 3 + l] = s * (h(0, 2, l) - h(2, 0, l));
        G[2 * 3 + l] = s * (h(1, 0, l) - h(0, 1, l));
      }
      return;
    }
  }
}

double BackgroundField::Term::chi(const double x[3], int branch) const {
  switch (kind) {
    case Uniform: {  // H = -grad chi = B / mu0
      const double d[3] = {x[0] - c[0], x[1] - c[1], x[2] - c[2]};
      return -dot3(B0, d) / units::mu0;
    }
    case Loop: {
      double zp, rv[3], rho;
      frame(x, zp, rv, rho);
      const double Om = bgsrc::loop_solid_angle(a, rho, zp), sg = zp < 0 ? -1.0 : 1.0;
      if (branch == 1) return sg * I * Om / (4.0 * bgsrc::kPi);
      return -sg * I * (2.0 * bgsrc::kPi - Om) / (4.0 * bgsrc::kPi);
    }
    case Dipole: {
      const double r[3] = {x[0] - c[0], x[1] - c[1], x[2] - c[2]};
      const double rn = std::max(norm3(r), kDipoleClamp);
      return dot3(m, r) / (4.0 * bgsrc::kPi * rn * rn * rn);
    }
    default:
      return 0.0;
  }
}

bool BackgroundField::Term::axisymmetric_about_z() const {
  switch (kind) {
    case Uniform:
      return along_z(e3) && on_z_axis(c);
    case Grid:
      return along_z(e3) && e3[2] > 0 && on_z_axis(c);
    case Loop:
    case Dipole:
      return along_z(e3) && on_z_axis(c);
    default:
      return false;
  }
}

// ------------------------------------------------------------------------------------------------ 3D queries
void BackgroundField::eval_legacy(const double x[3], double B[3], double* A) const {
  const double r = std::hypot(x[0], x[1]);
  double br = 0, bz = 0;
  this->B(r, x[2], br, bz);
  B[0] = r > 0 ? br * x[0] / r : 0.0;
  B[1] = r > 0 ? br * x[1] / r : 0.0;
  B[2] = bz;
  if (A) {
    A[0] = A[1] = A[2] = 0.0;
    if (r > 0) {
      const double a = psi(r, x[2]) / r;  // A_phi
      A[0] = -a * x[1] / r;
      A[1] = a * x[0] / r;
    }
  }
}

void BackgroundField::gradB_legacy(const double x[3], double G[9]) const {
  for (int k = 0; k < 9; ++k) G[k] = 0;
  if (type_ != 2) return;
  const double r = std::hypot(x[0], x[1]), e3[3] = {0, 0, 1};
  const double rh[3] = {r > 0 ? x[0] / r : 1.0, r > 0 ? x[1] / r : 0.0, 0.0};
  double br, bz, a1, a2, a3, a4;
  this->B(r, x[2], br, bz);
  dB(r, x[2], a1, a2, a3, a4);
  cylindrical_gradient(rh, e3, r, br, a1, a2, a3, a4, G);
}

int BackgroundField::grid_term() const {
  for (size_t k = 0; k < terms_.size(); ++k)
    if (terms_[k]->kind == Term::Grid || terms_[k]->kind == Term::GridA) return static_cast<int>(k);
  return -1;
}

bool BackgroundField::axisymmetric_about_z() const { return type_ == 3 ? axi_z_ : true; }

void BackgroundField::eval(const double x[3], double B[3], double* A) const {
  for (int k = 0; k < 3; ++k) {
    B[k] = 0;
    if (A) A[k] = 0;
  }
  if (type_ == 1 || type_ == 2) return eval_legacy(x, B, A);
  double b[3], a[3];
  for (const auto& t : terms_) {
    t->eval(x, b, A ? a : nullptr);
    for (int k = 0; k < 3; ++k) {
      B[k] += b[k];
      if (A) A[k] += a[k];
    }
  }
}

void BackgroundField::gradB(const double x[3], double G[9]) const {
  for (int k = 0; k < 9; ++k) G[k] = 0;
  if (type_ == 1 || type_ == 2) return gradB_legacy(x, G);
  double g[9];
  for (const auto& t : terms_) {
    t->gradB(x, g);
    for (int k = 0; k < 9; ++k) G[k] += g[k];
  }
}

bool BackgroundField::has_potential() const {
  if (type_ == 1) return true;
  if (type_ != 3) return false;
  return std::all_of(terms_.begin(), terms_.end(),
                     [](const auto& t) { return t->kind != Term::Grid && t->kind != Term::GridA; });
}

double BackgroundField::chi(const double x[3], int branch) const {
  if (type_ == 1) return -Bz0_ * x[2] / units::mu0;
  if (type_ != 3) return 0.0;
  double v = 0;
  for (const auto& t : terms_) v += t->chi(x, branch);
  return v;
}

bool BackgroundField::has_grid() const { return type_ == 2 || (type_ == 3 && grid_term() >= 0); }

double BackgroundField::edge_distance(const double x[3]) const {
  if (type_ == 2) return edge_distance(std::hypot(x[0], x[1]), x[2]);
  const int k = type_ == 3 ? grid_term() : -1;
  if (k < 0) return -std::numeric_limits<double>::infinity();
  const Term& t = *terms_[k];
  if (t.kind == Term::Grid) {
    double zp, rv[3], rho;
    t.frame(x, zp, rv, rho);
    return t.grid->edge_distance(rho, zp);
  }
  // the box of grid_A: minus the distance to the nearest face inside, the distance to the box outside
  bool in = true;
  double din = std::numeric_limits<double>::infinity(), dout2 = 0;
  for (int d = 0; d < 3; ++d) {
    const double lo = t.ga->ax[d].x.front(), hi = t.ga->ax[d].x.back();
    if (x[d] < lo || x[d] > hi) in = false;
    din = std::min({din, x[d] - lo, hi - x[d]});
    const double o = std::max({lo - x[d], 0.0, x[d] - hi});
    dout2 += o * o;
  }
  if (in) return din > 0 ? -din : 0.0;
  return std::sqrt(dout2);
}

double BackgroundField::tangential_at_edge(const double x[3]) const {
  if (type_ == 2) return rz_tangential_at_edge(*this, std::hypot(x[0], x[1]), x[2]);
  const int k = type_ == 3 ? grid_term() : -1;
  if (k < 0) return 0.0;
  const Term& t = *terms_[k];
  if (t.kind == Term::Grid) {
    double zp, rv[3], rho;
    t.frame(x, zp, rv, rho);
    return rz_tangential_at_edge(*t.grid, rho, zp);
  }
  // grid_A: the nearest face of the box, the point projected onto it (clamped into the box), B of the grid term there
  double p[3];
  int face_dim = 0;
  double best = std::numeric_limits<double>::infinity(), face_val = 0;
  for (int d = 0; d < 3; ++d) {
    const double lo = t.ga->ax[d].x.front(), hi = t.ga->ax[d].x.back();
    p[d] = std::clamp(x[d], lo, hi);
    if (p[d] - lo < best) best = p[d] - lo, face_dim = d, face_val = lo;
    if (hi - p[d] < best) best = hi - p[d], face_dim = d, face_val = hi;
  }
  p[face_dim] = face_val;
  double b[3];
  t.eval(p, b, nullptr);
  b[face_dim] = 0.0;
  return norm3(b);
}

double BackgroundField::source_distance(const double x[3]) const {
  double d = std::numeric_limits<double>::infinity();
  if (type_ == 3)
    for (const auto& t : terms_) d = std::min(d, t->source_distance(x));
  return d;
}

double BackgroundField::term_source_distance(int k, const double x[3]) const {
  return type_ == 3 ? terms_.at(k)->source_distance(x) : std::numeric_limits<double>::infinity();
}

int BackgroundField::n_terms() const {
  if (type_ == 3) return static_cast<int>(terms_.size());
  return active() ? 1 : 0;
}

BackgroundField::AxisInfo BackgroundField::axis(int k) const {
  AxisInfo info;
  if (type_ != 3) {
    info.axisymmetric = active();
    return info;
  }
  const Term& t = *terms_.at(k);
  info.axisymmetric = t.kind != Term::GridA;
  for (int i = 0; i < 3; ++i) {
    info.point[i] = t.c[i];
    info.dir[i] = t.e3[i];
  }
  return info;
}

void BackgroundField::eval_term(int k, const double x[3], double B[3], double* A) const {
  if (type_ != 3) return eval(x, B, A);
  terms_.at(k)->eval(x, B, A);
}

bool BackgroundField::free_space(int k) const { return type_ != 3 || terms_.at(k)->free_space; }
bool BackgroundField::psi_enabled(int k) const { return type_ != 3 || terms_.at(k)->psi; }
bool BackgroundField::center_given(int k) const { return type_ == 3 && terms_.at(k)->center_given; }

std::string BackgroundField::kind(int k) const {
  if (type_ == 1) return "uniform";
  if (type_ == 2) return "grid";
  if (type_ != 3) return "";
  static const char* names[] = {"uniform", "grid", "loop", "dipole", "grid_A"};
  return names[terms_.at(k)->kind];
}

std::string BackgroundField::term_path(int k) const { return type_ == 3 ? terms_.at(k)->path : "/background"; }

bool BackgroundField::term_contains_ball(int k, const double c[3], double R, nlohmann::json* needed) const {
  if (type_ == 2) {
    const double r = std::hypot(c[0], c[1]);
    if (needed) *needed = {{"r_max_m", r + R}, {"z_m", {c[2] - R, c[2] + R}}};
    return r + R <= r_.back() && z_.front() <= c[2] - R && c[2] + R <= z_.back();
  }
  if (type_ != 3) return true;
  const Term& t = *terms_.at(k);
  if (t.kind == Term::Grid) {  // in the frame: rho_c + R <= r_max, z_min <= z'_c - R, z'_c + R <= z_max
    double zp, rv[3], rho, r_lo, r_hi, z_lo, z_hi;
    t.frame(c, zp, rv, rho);
    t.grid->grid_box(r_lo, r_hi, z_lo, z_hi);
    if (needed) *needed = {{"frame", "the grid's (r, z) about its axis"}, {"r_max_m", rho + R}, {"z_m", {zp - R, zp + R}}};
    return rho + R <= r_hi && z_lo <= zp - R && zp + R <= z_hi;
  }
  if (t.kind == Term::GridA) {
    bool ok = true;
    nlohmann::json box = nlohmann::json::object();
    const char* names[3] = {"x_m", "y_m", "z_m"};
    for (int d = 0; d < 3; ++d) {
      ok = ok && t.ga->ax[d].x.front() <= c[d] - R && c[d] + R <= t.ga->ax[d].x.back();
      box[names[d]] = {c[d] - R, c[d] + R};
    }
    if (needed) *needed = box;
    return ok;
  }
  return true;
}

double BackgroundField::term_source_gap(int k, const double c[3], double R) const {
  if (type_ != 3) return std::numeric_limits<double>::infinity();
  const Term& t = *terms_.at(k);
  if (t.kind == Term::Dipole) {
    const double d[3] = {t.c[0] - c[0], t.c[1] - c[1], t.c[2] - c[2]};
    return std::fabs(norm3(d) - R);
  }
  if (t.kind != Term::Loop) return std::numeric_limits<double>::infinity();
  // the wire's distance from c ranges over [sqrt(|d|^2 + a^2 - 2 a |d_t|), sqrt(|d|^2 + a^2 + 2 a |d_t|)] (d = loop
  // centre - c, d_t its part in the loop's plane), continuously
  const double d[3] = {t.c[0] - c[0], t.c[1] - c[1], t.c[2] - c[2]};
  const double dz = dot3(d, t.e3), d2 = dot3(d, d), dt = std::sqrt(std::max(d2 - dz * dz, 0.0));
  const double lo = std::sqrt(std::max(d2 + t.a * t.a - 2 * t.a * dt, 0.0)), hi = std::sqrt(d2 + t.a * t.a + 2 * t.a * dt);
  if (R >= lo && R <= hi) return 0.0;
  return R < lo ? lo - R : R - hi;
}

double BackgroundField::term_div_eta(int k, const double c[3], double R, int nt, double* h) const {
  if (h) *h = 0;
  if (type_ != 3 || terms_.at(k)->kind != Term::GridA) return 0.0;
  const bgsrc::GridA& g = *terms_[k]->ga;
  if (h) *h = g.h_max;
  std::vector<double> ct, wt;
  bgsrc::gauss_legendre(nt, ct, wt);
  const int np = 2 * nt;
  double sdiv = 0, sa = 0, sw = 0;
  for (int i = 0; i < nt; ++i) {
    const double st = std::sqrt(std::max(0.0, 1.0 - ct[i] * ct[i]));
    for (int j = 0; j < np; ++j) {
      const double ph = 2.0 * bgsrc::kPi * (j + 0.5) / np, w = wt[i];
      const double x[3] = {c[0] + R * st * std::cos(ph), c[1] + R * st * std::sin(ph), c[2] + R * ct[i]};
      double a3[3], J[9];
      g.eval(x, a3, J, nullptr);
      const double dv = J[0] + J[4] + J[8];
      sdiv += w * dv * dv;
      sa += w * dot3(a3, a3);
      sw += w;
    }
  }
  return sa > 0 ? R * std::sqrt(sdiv / sw) / std::sqrt(sa / sw) : 0.0;
}

void BackgroundField::eval_psi(const double x[3], double A[3]) const {
  for (int k = 0; k < 3; ++k) A[k] = 0;
  if (type_ != 3) {
    double b[3];
    return eval(x, b, A);
  }
  double b[3], a[3];
  for (const auto& t : terms_) {
    if (!t->psi) continue;
    t->eval(x, b, a);
    for (int k = 0; k < 3; ++k) A[k] += a[k];
  }
}

double BackgroundField::psi_in_flux(double r, double z) const {
  if (type_ != 3) return psi(r, z);
  const double x[3] = {r, 0.0, z};
  double a[3];
  eval_psi(x, a);
  return r * a[1];
}

size_t BackgroundField::memory_bytes() const {
  size_t n = 0;
  for (const auto& t : terms_)
    if (t->kind == Term::GridA) n += 24 * t->ga->ax[0].x.size() * t->ga->ax[1].x.size() * t->ga->ax[2].x.size();
  return n;
}

nlohmann::json BackgroundField::describe() const {
  using nlohmann::json;
  json terms = json::array(), kinds = json::array();
  for (int k = 0; k < n_terms(); ++k) {
    json t = {{"kind", kind(k)}, {"path", term_path(k)}, {"psi", psi_enabled(k)}};
    if (type_ == 3) {
      const Term& tt = *terms_[k];
      t["scale"] = tt.s;
      if (tt.kind != Term::GridA) {
        t["center_m"] = {tt.c[0], tt.c[1], tt.c[2]};
        t["axis"] = {tt.e3[0], tt.e3[1], tt.e3[2]};
      }
      if (tt.kind == Term::Uniform) t["center_given"] = tt.center_given;
      if (tt.kind == Term::GridA) {
        t["gauge"] = tt.free_space ? "free_space" : "unspecified";
        t["nodes"] = {tt.ga->ax[0].x.size(), tt.ga->ax[1].x.size(), tt.ga->ax[2].x.size()};
      }
    }
    kinds.push_back(t["kind"]);
    terms.push_back(t);
  }
  return {{"kinds", kinds}, {"terms", terms}, {"memory_bytes", memory_bytes()},
          {"axisymmetric_about_z", axisymmetric_about_z()}};
}

bool BackgroundField::term_axisymmetric_about_z(int k) const {
  return type_ != 3 || terms_.at(k)->axisymmetric_about_z();
}

void check_dipoles_outside(const BackgroundField& bg, const double c[3], double R) {
  if (!(R > 0)) return;
  for (int k = 0; k < bg.n_terms(); ++k) {
    if (bg.kind(k) != "dipole") continue;
    const BackgroundField::AxisInfo ax = bg.axis(k);
    const double d = std::sqrt((ax.point[0] - c[0]) * (ax.point[0] - c[0]) + (ax.point[1] - c[1]) * (ax.point[1] - c[1]) +
                               (ax.point[2] - c[2]) * (ax.point[2] - c[2]));
    if (d > R) continue;
    throw Error(strcat("the background's dipole lies inside the meshed domain (", d, " m from the domain centre, radius ",
                       R, " m): its 1/r^2 potential and 1/r^3 field are not integrated accurately by the elements "
                       "around it (errors of a few % of the pickup flux, which refining does not reduce)"),
                bg.term_path(k),
                "Place the dipole outside the domain sphere (move it, or make mesh.domain_radius smaller than its "
                "distance from the domain centre; with a pickup at least 0.1 R1 outside it), or model the source as a "
                "loop or a winding.",
                model::codes::background_dipole_in_domain,
                nlohmann::json{{"term", k}, {"path", bg.term_path(k)}, {"distance_m", d}, {"domain_radius_m", R},
                               {"domain_center_m", {c[0], c[1], c[2]}}}
                    .dump());
  }
}

void check_psi_offered(const spec::Background& b, const BackgroundField& bg, const double c[3], double R1,
                       std::vector<Error>& warnings) {
  using nlohmann::json;
  const int n = bg.n_terms();
  auto refuse = [&](int k, const std::string& reason, const std::string& what, const std::string& hint, json extra) {
    json det = {{"reason", reason}, {"term", k}, {"path", bg.term_path(k)}, {"kind", bg.kind(k)}};
    for (auto it = extra.begin(); it != extra.end(); ++it) det[it.key()] = it.value();
    throw Error(what, bg.term_path(k), hint, model::codes::background_psi_not_established, det.dump());
  };
  const std::string out = "or set \"psi\": false on the term (it then acts on the static problem only), or remove the pickup.";
  for (int k = 0; k < n; ++k) {
    if (!bg.psi_enabled(k)) continue;
    const spec::Background& tb = b.type == "sum" ? b.terms.at(k) : b;
    const std::string kind = bg.kind(k);
    if (kind == "grid_A" && !bg.free_space(k))
      refuse(k, "gauge_unspecified",
             "the pickup flux needs the free-space potential of the background's sources on the domain sphere, and "
             "this grid_A is not declared \"gauge\": \"free_space\"",
             "Declare \"gauge\": \"free_space\" if A is mu0/(4 pi) int J/|x - x'| of all the currents and magnetization "
             "that make the field (no boundary, zero at infinity); " + out, json::object());
    if (kind == "uniform" && !tb.has_center && (tb.has_B || tb.has_axis))
      refuse(k, "uniform_axis_unspecified",
             "a uniform field given off the default path enters the pickup flux only with its magnet's axis: the flux "
             "depends on where the axis of the magnet that makes the field lies, which the field in the domain does "
             "not determine",
             "Give `center` (a point on the axis of the magnet that makes this field), " + out, json::object());
    if (!(R1 > 0)) continue;
    if (kind == "grid" || kind == "grid_A") {
      // a legacy grid whose axis passes through the centre keeps today's behaviour (A = 0 outside the grid)
      bool exempt = false;
      if (bg.legacy()) exempt = std::hypot(c[0], c[1]) <= 1e-9 * R1;
      json needed;
      if (!exempt && !bg.term_contains_ball(k, c, R1, &needed))
        refuse(k, "domain_sphere_outside_grid",
               strcat("the grid does not contain the domain sphere (centre (", c[0], ", ", c[1], ", ", c[2],
                      ") m, radius ", R1, " m): the pickup flux needs the background's potential on all of it"),
               "Enlarge the grid to the box in details.needed, or make mesh.domain_radius smaller, " + out,
               json{{"needed", needed}, {"domain_center_m", {c[0], c[1], c[2]}}, {"domain_radius_m", R1}});
    }
    if (kind == "loop" || kind == "dipole") {
      const double gap = bg.term_source_gap(k, c, R1);
      if (gap < 0.1 * R1)
        refuse(k, "source_on_domain_sphere",
               strcat("the ", kind == "loop" ? "loop's wire" : "dipole", " lies ", gap, " m from the domain sphere (radius ",
                      R1, " m), closer than a tenth of its radius: the exterior term of the pickup flux is not "
                      "resolved there"),
               "Change mesh.domain_radius so that the sphere passes at least 0.1 R1 from every wire and dipole, " + out,
               json{{"gap_m", gap}, {"domain_radius_m", R1}});
    }
    if (kind == "grid_A") {
      double h = 0;
      const double eta = bg.term_div_eta(k, c, R1, 48, &h);
      json det = {{"eta", eta}, {"h_over_R1", h / R1}, {"term", k}, {"path", bg.term_path(k)}};
      if (eta > 0.05)
        refuse(k, "not_divergence_free",
               strcat("A is not divergence-free on the domain sphere, or the grid is too coarse there (eta = R1 rms(div A) "
                      "/ rms|A| = ", eta, "; eta falls as h^3: refine and compare)"),
               "Give the free-space potential (it is divergence-free), refine the grid near the domain sphere, " + out,
               json{{"eta", eta}, {"h_over_R1", h / R1}});
      if (eta > 1e-3)
        warnings.push_back(Error(
            strcat("the grid_A potential has a divergence on the domain sphere (eta = R1 rms(div A) / rms|A| = ", eta,
                   ", h / R1 = ", h / R1, "): A is not divergence-free there or the grid is too coarse (eta falls as "
                   "h^3); this check cannot see the harmonic gradients that change the pickup flux"),
            bg.term_path(k), "Refine the grid near the domain sphere and compare the pickup flux.",
            model::codes::background_div_check, det.dump()));
    }
  }
}

}  // namespace axmp
