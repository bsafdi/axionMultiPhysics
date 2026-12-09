// The analytic sources of a background (a filamentary circular loop: its field and its scalar potential) and the
// interpolant of a vector potential given on a 3D grid.
#include <algorithm>
#include <cmath>
#include <vector>

#include "axionmultiphysics/units.hpp"
#include "background_terms.hpp"

namespace axmp::bgsrc {

namespace {

// The arithmetic-geometric mean from the complementary modulus kc (k^2 = k2 = 1 - kc^2, both given so that neither is
// formed by a difference): K(k) and S = sum_{n >= 1} 2^n c_n^2, with E(k) = K (1 - k2/2 - S/2) and the identities
// (2 - k2) K - 2 E = K S, K - E = K (k2 + S)/2 (Abramowitz and Stegun 17.6). c_1 = (1 - kc)/2 is written as
// k2 / (2 (1 + kc)); every term is positive, so nothing cancels.
void agm(double kc, double k2, double& K, double& S) {
  double c = k2 / (2.0 * (1.0 + kc));
  double an = 0.5 * (1.0 + kc), bn = std::sqrt(kc);
  S = 2.0 * c * c;
  double p = 2.0;
  for (int n = 1; n < 40 && c * c >= 1e-34; ++n) {
    const double a1 = 0.5 * (an + bn);
    bn = std::sqrt(an * bn);
    c = c * c / (4.0 * a1);
    an = a1;
    p *= 2.0;
    S += p * c * c;
  }
  K = 0.5 * kPi / an;
}

}  // namespace

void ellip_KE(double kc, double& K, double& E) {
  const double k2 = (1.0 - kc) * (1.0 + kc);
  double S;
  agm(kc, k2, K, S);
  E = K * (1.0 - 0.5 * k2 - 0.5 * S);
}

void loop_meridional(double a, double I, double rho, double z, double& psi, double& Brho, double& Bz) {
  // Smythe 7.10, Jackson 5.37, rewritten without cancellation: with s = a^2 + rho^2 + z^2, al2 = (a - rho)^2 + z^2,
  // be = sqrt((a + rho)^2 + z^2), k2 = 4 a rho / be^2, kc = sqrt(al2) / be:
  //   psi = mu0 I/(4 pi) be K S,
  //   B_rho = mu0 I/(2 pi) z K [4 a^2 rho / be^2 - s S/(2 rho)] / (al2 be),
  //   B_z = mu0 I/(2 pi) K [2 a (a - rho) - (a^2 - rho^2 - z^2)(k2 + S)/2] / (al2 be).
  // The textbook (K, E) combinations cancel to O(rho^2) near the axis; these do not. On the wire (al2 = 0) the field
  // is infinite: al2 is clamped at (1e-12 a)^2.
  const double mu0 = units::mu0;
  const double d = a - rho;
  const double al2 = std::max(d * d + z * z, 1e-24 * a * a);
  const double be2 = (a + rho) * (a + rho) + z * z, be = std::sqrt(be2);
  const double k2 = 4.0 * a * rho / be2, kc = std::sqrt(al2 / be2);
  double K, S;
  agm(kc, k2, K, S);
  const double s = a * a + rho * rho + z * z;
  psi = mu0 * I / (4.0 * kPi) * be * K * S;
  const double pref = mu0 * I / (2.0 * kPi) * K / (al2 * be);
  Brho = rho > 0 ? pref * z * (4.0 * a * a * rho / be2 - s * S / (2.0 * rho)) : 0.0;
  Bz = pref * (2.0 * a * d - (d * (a + rho) - z * z) * (k2 + S) * 0.5);
}

double carlson_RF(double x, double y, double z) {
  // B. C. Carlson, Numer. Algorithms 10, 13 (1995): the duplication theorem until the arguments agree to errtol;
  // the remaining error is O(errtol^6).
  const double errtol = 8e-4;
  double xt = x, yt = y, zt = z, ave = 0, dx = 0, dy = 0, dz = 0;
  for (int it = 0; it < 100; ++it) {
    const double sx = std::sqrt(xt), sy = std::sqrt(yt), sz = std::sqrt(zt);
    const double lam = sx * (sy + sz) + sy * sz;
    xt = 0.25 * (xt + lam);
    yt = 0.25 * (yt + lam);
    zt = 0.25 * (zt + lam);
    ave = (xt + yt + zt) / 3.0;
    dx = (ave - xt) / ave;
    dy = (ave - yt) / ave;
    dz = (ave - zt) / ave;
    if (std::max({std::fabs(dx), std::fabs(dy), std::fabs(dz)}) < errtol) break;
  }
  const double e2 = dx * dy - dz * dz, e3 = dx * dy * dz;
  return (1.0 + (e2 / 24.0 - 0.1 - 3.0 * e3 / 44.0) * e2 + e3 / 14.0) / std::sqrt(ave);
}

double carlson_RD(double x, double y, double z) {
  const double errtol = 5e-4;
  const double C1 = 3.0 / 14.0, C2 = 1.0 / 6.0, C3 = 9.0 / 22.0, C4 = 3.0 / 26.0, C5 = 0.25 * C3, C6 = 1.5 * C4;
  double xt = x, yt = y, zt = z, sum = 0, fac = 1, ave = 0, dx = 0, dy = 0, dz = 0;
  for (int it = 0; it < 100; ++it) {
    const double sx = std::sqrt(xt), sy = std::sqrt(yt), sz = std::sqrt(zt);
    const double lam = sx * (sy + sz) + sy * sz;
    sum += fac / (sz * (zt + lam));
    fac *= 0.25;
    xt = 0.25 * (xt + lam);
    yt = 0.25 * (yt + lam);
    zt = 0.25 * (zt + lam);
    ave = 0.2 * (xt + yt + 3.0 * zt);
    dx = (ave - xt) / ave;
    dy = (ave - yt) / ave;
    dz = (ave - zt) / ave;
    if (std::max({std::fabs(dx), std::fabs(dy), std::fabs(dz)}) < errtol) break;
  }
  const double ea = dx * dy, eb = dz * dz, ec = ea - eb, ed = ea - 6.0 * eb, ee = ed + ec + ec;
  return 3.0 * sum + fac * (1.0 + ed * (-C1 + C5 * ed - C6 * dz * ee) + dz * (C2 * ee + dz * (-C3 * ec + dz * C4 * ea))) /
                         (ave * std::sqrt(ave));
}

double loop_solid_angle(double a, double rho, double z) {
  // Paxton's form with Heuman's Lambda_0 (F. Paxton, Rev. Sci. Instrum. 30, 254 (1959)):
  //   Omega = 2 pi - pi L0 - (2|z|/be) K (rho < a),  pi - (2|z|/be) K (rho = a),  pi L0 - (2|z|/be) K (rho > a),
  //   L0 = (2/pi) [E F_i + K E_i - K F_i] with F_i = F(xi, k'), E_i = E(xi, k'), sin xi = |z| / sqrt(al2),
  // the incomplete integrals by Carlson's R_F and R_D, F_i - E_i = (kc^2 sin^3 xi / 3) R_D (no difference formed).
  z = std::fabs(z);
  const double d = a - rho;
  if (z == 0.0) return d > 0 ? 2.0 * kPi : (d < 0 ? 0.0 : kPi);
  const double al2 = d * d + z * z, be2 = (a + rho) * (a + rho) + z * z, be = std::sqrt(be2);
  const double kc = std::sqrt(al2 / be2);
  double K, E;
  ellip_KE(kc, K, E);
  const double axial = 2.0 * z / be * K;
  if (d == 0.0) return kPi - axial;
  const double sx = z / std::sqrt(al2), c2 = d * d / al2, y = (a + rho) * (a + rho) / be2;  // y = 1 - kc^2 sin^2 xi
  const double Fi = sx * carlson_RF(c2, y, 1.0);
  const double FmE = kc * kc * sx * sx * sx / 3.0 * carlson_RD(c2, y, 1.0);
  const double L0 = 2.0 / kPi * (E * Fi - K * FmE);
  return d > 0 ? 2.0 * kPi - kPi * L0 - axial : kPi * L0 - axial;
}

void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.assign(n, 0.0);
  w.assign(n, 0.0);
  for (int i = 0; i < (n + 1) / 2; ++i) {
    double z = std::cos(kPi * (i + 0.75) / (n + 0.5)), pp = 0;
    for (int it = 0; it < 100; ++it) {
      double p1 = 1, p2 = 0;
      for (int j = 1; j <= n; ++j) {
        const double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1.0);
      const double dz = p1 / pp;
      z -= dz;
      if (std::fabs(dz) < 1e-16) break;
    }
    x[i] = -z;
    x[n - 1 - i] = z;
    w[i] = w[n - 1 - i] = 2.0 / ((1.0 - z * z) * pp * pp);
  }
}

SolidHarmonics::SolidHarmonics(int L_) : L(L_) {
  const size_t n = static_cast<size_t>(L + 1) * (L + 1);
  C.assign(n, 0.0);
  S.assign(n, 0.0);
  gC.assign(3 * n, 0.0);
  gS.assign(3 * n, 0.0);
}

void SolidHarmonics::eval(const double d[3], bool grad) {
  const double x = d[0], y = d[1], z = d[2], r2 = x * x + y * y + z * z;
  for (int m = 0; m <= L; ++m) {
    const int mm = at(m, m);
    if (m == 0) {
      C[mm] = 1.0;
      S[mm] = 0.0;
      if (grad)
        for (int j = 0; j < 3; ++j) gC[3 * mm + j] = gS[3 * mm + j] = 0.0;
    } else {
      const int p = at(m - 1, m - 1);
      const double c0 = C[p], s0 = S[p], f = -1.0 / (2.0 * m);
      C[mm] = f * (x * c0 - y * s0);
      S[mm] = f * (y * c0 + x * s0);
      if (grad) {
        const double* gc = &gC[3 * p];
        const double* gs = &gS[3 * p];
        gC[3 * mm + 0] = f * (c0 + x * gc[0] - y * gs[0]);
        gC[3 * mm + 1] = f * (x * gc[1] - s0 - y * gs[1]);
        gC[3 * mm + 2] = f * (x * gc[2] - y * gs[2]);
        gS[3 * mm + 0] = f * (y * gc[0] + s0 + x * gs[0]);
        gS[3 * mm + 1] = f * (c0 + y * gc[1] + x * gs[1]);
        gS[3 * mm + 2] = f * (y * gc[2] + x * gs[2]);
      }
    }
    for (int l = m + 1; l <= L; ++l) {
      const int i1 = at(l - 1, m), i0 = at(l, m);
      const bool two = l - 2 >= m;
      const int i2 = two ? at(l - 2, m) : 0;
      const double f = 1.0 / ((l + m) * static_cast<double>(l - m)), a = 2.0 * l - 1.0;
      for (int t = 0; t < 2; ++t) {
        std::vector<double>& T = t == 0 ? C : S;
        std::vector<double>& gT = t == 0 ? gC : gS;
        const double t1 = T[i1], t2 = two ? T[i2] : 0.0;
        T[i0] = f * (a * z * t1 - r2 * t2);
        if (grad) {
          const double xs[3] = {x, y, z};
          for (int j = 0; j < 3; ++j) {
            const double g1 = gT[3 * i1 + j], g2 = two ? gT[3 * i2 + j] : 0.0;
            gT[3 * i0 + j] = f * (a * ((j == 2 ? t1 : 0.0) + z * g1) - (2.0 * xs[j] * t2 + r2 * g2));
          }
        }
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------ grid_A
void Axis1D::build(const std::vector<double>& nodes) {
  x = nodes;
  const int n = static_cast<int>(x.size());
  w = std::min(5, n);
  lo.assign(n, 0);
  s.assign(static_cast<size_t>(n) * w, 0.0);
  for (int i = 0; i < n; ++i) {
    const int l = std::min(std::max(i - 2, 0), n - w);
    lo[i] = l;
    // d/dx at x_i of the Lagrange basis polynomial of node k of the window
    for (int kk = 0; kk < w; ++kk) {
      const int k = l + kk;
      double v;
      if (k == i) {
        v = 0;
        for (int mm = 0; mm < w; ++mm)
          if (l + mm != i) v += 1.0 / (x[i] - x[l + mm]);
      } else {
        double num = 1, den = 1;
        for (int mm = 0; mm < w; ++mm) {
          const int m = l + mm;
          if (m != k && m != i) num *= x[i] - x[m];
          if (m != k) den *= x[k] - x[m];
        }
        v = num / den;
      }
      s[static_cast<size_t>(i) * w + kk] = v;
    }
  }
}

void Axis1D::weights(double q, int& first, int& n, double W[6], double D[6], double DD[6]) const {
  const int nn = static_cast<int>(x.size());
  const int i = std::clamp(static_cast<int>(std::upper_bound(x.begin(), x.end(), q) - x.begin()) - 1, 0, nn - 2);
  const double h = x[i + 1] - x[i], t = (q - x[i]) / h;
  const double t2 = t * t, t3 = t2 * t;
  // cubic Hermite basis: values at node 0/1 (h00, h01), slopes at node 0/1 (h10, h11), in t
  const double h00 = 2 * t3 - 3 * t2 + 1, h01 = -2 * t3 + 3 * t2, h10 = t3 - 2 * t2 + t, h11 = t3 - t2;
  const double d00 = 6 * t2 - 6 * t, d01 = -6 * t2 + 6 * t, d10 = 3 * t2 - 4 * t + 1, d11 = 3 * t2 - 2 * t;
  const double e00 = 12 * t - 6, e01 = -12 * t + 6, e10 = 6 * t - 4, e11 = 6 * t - 2;
  first = std::min(lo[i], lo[i + 1]);
  const int last = std::max({lo[i] + w - 1, lo[i + 1] + w - 1, i + 1});
  n = last - first + 1;
  for (int k = 0; k < n; ++k) W[k] = D[k] = DD[k] = 0.0;
  W[i - first] += h00;
  W[i + 1 - first] += h01;
  D[i - first] += d00 / h;
  D[i + 1 - first] += d01 / h;
  DD[i - first] += e00 / (h * h);
  DD[i + 1 - first] += e01 / (h * h);
  for (int kk = 0; kk < w; ++kk) {
    const double si = s[static_cast<size_t>(i) * w + kk], sj = s[static_cast<size_t>(i + 1) * w + kk];
    const int a = lo[i] + kk - first, b = lo[i + 1] + kk - first;
    W[a] += h * h10 * si;
    W[b] += h * h11 * sj;
    D[a] += d10 * si;
    D[b] += d11 * sj;
    DD[a] += e10 / h * si;
    DD[b] += e11 / h * sj;
  }
}

bool GridA::eval(const double x[3], double Aout[3], double J[9], double* H) const {
  for (int c = 0; c < 3; ++c) Aout[c] = 0.0;
  for (int k = 0; k < 9; ++k) J[k] = 0.0;
  if (H)
    for (int k = 0; k < 27; ++k) H[k] = 0.0;
  if (!inside(x)) return false;
  int f[3], n[3];
  double W[3][6], D[3][6], DD[3][6];
  for (int d = 0; d < 3; ++d) ax[d].weights(x[d], f[d], n[d], W[d], D[d], DD[d]);
  const size_t nx = ax[0].x.size(), ny = ax[1].x.size();
  for (int c = 0; c < 3; ++c) {
    const std::vector<double>& T = *A[c];
    double v = 0, jx = 0, jy = 0, jz = 0, hxx = 0, hyy = 0, hzz = 0, hxy = 0, hxz = 0, hyz = 0;
    for (int kz = 0; kz < n[2]; ++kz)
      for (int ky = 0; ky < n[1]; ++ky) {
        const size_t row = ((static_cast<size_t>(f[2] + kz)) * ny + static_cast<size_t>(f[1] + ky)) * nx + f[0];
        double sW = 0, sD = 0, sDD = 0;
        for (int kx = 0; kx < n[0]; ++kx) {
          const double t = T[row + kx];
          sW += W[0][kx] * t;
          sD += D[0][kx] * t;
          sDD += DD[0][kx] * t;
        }
        const double wz = W[2][kz], dz = D[2][kz], wy = W[1][ky], dy = D[1][ky];
        v += wz * wy * sW;
        jx += wz * wy * sD;
        jy += wz * dy * sW;
        jz += dz * wy * sW;
        if (H) {
          hxx += wz * wy * sDD;
          hyy += wz * DD[1][ky] * sW;
          hzz += DD[2][kz] * wy * sW;
          hxy += wz * dy * sD;
          hxz += dz * wy * sD;
          hyz += dz * dy * sW;
        }
      }
    Aout[c] = v;
    J[3 * c + 0] = jx;
    J[3 * c + 1] = jy;
    J[3 * c + 2] = jz;
    if (H) {
      double* h = H + 9 * c;
      h[0] = hxx, h[1] = hxy, h[2] = hxz;
      h[3] = hxy, h[4] = hyy, h[5] = hyz;
      h[6] = hxz, h[7] = hyz, h[8] = hzz;
    }
  }
  return true;
}

}  // namespace axmp::bgsrc
