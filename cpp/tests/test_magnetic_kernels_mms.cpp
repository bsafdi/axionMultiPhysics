// A manufactured solution for the reduced-field formulation with the pointwise kernels (cpp/src/magnetic_kernels.hpp):
// a magnetic block inside vacuum, in a non-uniform background that is curl-free and divergence-free, with the total
// field passing through the knee of the law inside the block.
//
// The load is the Galerkin load of the TOTAL-field problem at the exact solution, computed here from the law's own
// H(|B|) without the kernels:   b_i = int H(B_bg + curl u_ex) . curl phi_i + eps u_ex . phi_i,
// with H = nu_vac B in vacuum. The discrete problem uses the kernels as the engines will: magnetic elements through
// the background branch, F = H(B_bg + curl u) - nu_vac B_bg; vacuum elements through the branch without a background,
// F = nu_vac curl u. The two problems have the same solution only if the background cancels: int nu_vac B_bg . curl
// phi_i = 0 over the whole domain for a curl-free B_bg (exactly, here, since B_bg is linear and the quadrature is exact
// for it). A kernel that subtracts anything but nu_vac B_bg in the magnetic elements leaves a current sheet on the
// block's surface, and the error then does not decrease under refinement.
//
// Measured on meshes of decreasing size h, for each law:
//   - residual: Newton on the kernel residual converges (relative residual 1e-11), with an Armijo search on the
//     kernel merit; the L2 error of the discrete field against B_ex = curl u_ex converges at order 1 (lowest-order
//     elements);
//   - energy: the merit at the discrete solution lies below the merit at the interpolant of u_ex, and the gap
//     converges at order 2;
//   - tangent: Newton converges in few iterations (a wrong tangent turns the quadratic convergence of a law with a
//     continuous dH/dB into a linear one).
// Part 1 is planar (A_z, P1 triangles, the 2D form: B = (dA/dy, -dA/dx), assembled in projections on b_i as the
// axisymmetric engine does); part 2 is 3D (MFEM's lowest-order Nedelec tetrahedra, the vector form, assembled through
// MFEM's integrators as the 3D engine does, with a gauge mass eps).
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "../src/magnetic_kernels.hpp"
#include "axionmultiphysics/materials.hpp"
#include "axionmultiphysics/units.hpp"
#include "mfem.hpp"

namespace mk = axmp::magnetic;
using axmp::BHLaw;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  }
}

const double nu_vac = 1.0 / axmp::units::mu0;

// laws of moderate permeability (the Galerkin error in the block grows with the contrast; the formulation does not)
std::unique_ptr<BHLaw> knee_law() { return std::make_unique<axmp::KneeBH>(50.0, 1.8); }
// a generic synthetic table with initial mu_r near 50, convex, within its range for the fields below
std::unique_ptr<BHLaw> table_law() {
  return std::make_unique<axmp::TableBH>(std::vector<double>{0.4, 0.8, 1.2, 1.5, 1.8, 2.1, 2.5, 3.0},
                                         std::vector<double>{6400, 13000, 21000, 35000, 70000, 150000, 330000, 700000});
}

struct Run {
  double h, err, gap;
  int newton;
  double frac_above;  // fraction of the block's quadrature points with |B_tot| above the knee
  bool converged;
};

// ======================================================================================================== planar
// background: B_bg = (Bx0 - G y, By0 - G x), curl-free and divergence-free
const double kBx0 = 1.4, kBy0 = 0.3, kG = 0.5;
void bg2(double x, double y, double B[2]) {
  B[0] = kBx0 - kG * y;
  B[1] = kBy0 - kG * x;
}
// exact A_z and B = (dA/dy, -dA/dx)
const double kA = 0.54, kK = 1.3;
double A_ex(double x, double y) { return kA * std::sin(kK * x + 0.3) * std::sin(kK * y + 0.7); }
void B_ex2(double x, double y, double B[2]) {
  B[0] = kA * kK * std::sin(kK * x + 0.3) * std::cos(kK * y + 0.7);
  B[1] = -kA * kK * std::cos(kK * x + 0.3) * std::sin(kK * y + 0.7);
}

// Dunavant's 7-point rule, degree 5 (barycentric coordinates, weights summing to 1)
const double kQ[7][4] = {{1.0 / 3, 1.0 / 3, 1.0 / 3, 0.225},
                         {0.059715871789770, 0.470142064105115, 0.470142064105115, 0.132394152788506},
                         {0.470142064105115, 0.059715871789770, 0.470142064105115, 0.132394152788506},
                         {0.470142064105115, 0.470142064105115, 0.059715871789770, 0.132394152788506},
                         {0.797426985353087, 0.101286507323456, 0.101286507323456, 0.125939180544827},
                         {0.101286507323456, 0.797426985353087, 0.101286507323456, 0.125939180544827},
                         {0.101286507323456, 0.101286507323456, 0.797426985353087, 0.125939180544827}};

struct Planar {
  int n;
  std::vector<double> x, y;
  std::vector<std::array<int, 3>> tri;
  std::vector<char> mag;
  std::vector<double> area;
  std::vector<std::array<double, 6>> b;  // per element, per vertex: b_v = (dN_v/dy, -dN_v/dx)
  std::vector<int> free_of;              // node -> unknown index, -1 on the boundary
  int nfree = 0;
  const BHLaw* law = nullptr;
  std::vector<double> load;              // per unknown
};

Planar planar_mesh(int n, const BHLaw* law) {
  Planar P;
  P.n = n;
  P.law = law;
  const int nv = n + 1;
  for (int j = 0; j <= n; ++j)
    for (int i = 0; i <= n; ++i) {
      P.x.push_back(-1.0 + 2.0 * i / n);
      P.y.push_back(-1.0 + 2.0 * j / n);
    }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const int a = j * nv + i, b = a + 1, c = a + nv, d = c + 1;
      P.tri.push_back({a, b, d});
      P.tri.push_back({a, d, c});
    }
  for (const auto& t : P.tri) {
    const double x0 = P.x[t[0]], y0 = P.y[t[0]], x1 = P.x[t[1]], y1 = P.y[t[1]], x2 = P.x[t[2]], y2 = P.y[t[2]];
    const double det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    P.area.push_back(0.5 * std::fabs(det));
    // gradients of the barycentric coordinates
    const double gx[3] = {(y1 - y2) / det, (y2 - y0) / det, (y0 - y1) / det};
    const double gy[3] = {(x2 - x1) / det, (x0 - x2) / det, (x1 - x0) / det};
    P.b.push_back({gy[0], -gx[0], gy[1], -gx[1], gy[2], -gx[2]});
    const double cx = (x0 + x1 + x2) / 3, cy = (y0 + y1 + y2) / 3;
    P.mag.push_back(std::fabs(cx) < 0.5 && std::fabs(cy) < 0.5);
  }
  P.free_of.assign(P.x.size(), -1);
  for (size_t v = 0; v < P.x.size(); ++v)
    if (std::fabs(std::fabs(P.x[v]) - 1) > 1e-12 && std::fabs(std::fabs(P.y[v]) - 1) > 1e-12) P.free_of[v] = P.nfree++;
  // the total-field Galerkin load of the exact solution, from the law's H(|B|) (not the kernels)
  P.load.assign(P.nfree, 0.0);
  for (size_t e = 0; e < P.tri.size(); ++e) {
    const auto& t = P.tri[e];
    double Hint[2] = {0, 0};
    for (const auto& q : kQ) {
      const double xq = q[0] * P.x[t[0]] + q[1] * P.x[t[1]] + q[2] * P.x[t[2]];
      const double yq = q[0] * P.y[t[0]] + q[1] * P.y[t[1]] + q[2] * P.y[t[2]];
      double Bb[2], Be[2];
      bg2(xq, yq, Bb);
      B_ex2(xq, yq, Be);
      const double Bt[2] = {Bb[0] + Be[0], Bb[1] + Be[1]}, bt = std::hypot(Bt[0], Bt[1]);
      const double s = P.mag[e] ? law->H(bt) / bt : nu_vac;
      Hint[0] += q[3] * P.area[e] * s * Bt[0];
      Hint[1] += q[3] * P.area[e] * s * Bt[1];
    }
    for (int v = 0; v < 3; ++v)
      if (P.free_of[t[v]] >= 0) P.load[P.free_of[t[v]]] += Hint[0] * P.b[e][2 * v] + Hint[1] * P.b[e][2 * v + 1];
  }
  return P;
}

// the reduced-field operator with the kernels: residual (free rows), optional tangent, merit
double planar_assemble(const Planar& P, const std::vector<double>& A, std::vector<double>* R,
                       Eigen::SparseMatrix<double>* K, double* frac_above = nullptr) {
  std::vector<Eigen::Triplet<double>> trips;
  if (R) R->assign(P.nfree, 0.0);
  double merit = 0;
  long above = 0, inmag = 0;
  for (size_t e = 0; e < P.tri.size(); ++e) {
    const auto& t = P.tri[e];
    double Br = 0, Bz = 0;
    for (int v = 0; v < 3; ++v) {
      Br += A[t[v]] * P.b[e][2 * v];
      Bz += A[t[v]] * P.b[e][2 * v + 1];
    }
    const double Bn = std::sqrt(Br * Br + Bz * Bz);
    for (const auto& q : kQ) {
      mk::Point2D p;
      if (P.mag[e]) {
        const double xq = q[0] * P.x[t[0]] + q[1] * P.x[t[1]] + q[2] * P.x[t[2]];
        const double yq = q[0] * P.y[t[0]] + q[1] * P.y[t[1]] + q[2] * P.y[t[2]];
        double Bb[2];
        bg2(xq, yq, Bb);
        p = mk::point_2d(P.law, 0.0, Br, Bz, Bn, Bb);
        ++inmag;
        if (std::hypot(p.Br, p.Bz) > 1.8) ++above;
      } else {
        p = mk::point_2d(nullptr, nu_vac, Br, Bz, Bn, nullptr);
      }
      const double wa = q[3] * P.area[e];
      merit += wa * p.w;
      for (int v = 0; v < 3; ++v) {
        const int iv = P.free_of[t[v]];
        if (iv < 0) continue;
        if (R) (*R)[iv] += wa * mk::residual_2d(p, P.b[e][2 * v], P.b[e][2 * v + 1]);
        if (K)
          for (int w = 0; w < 3; ++w) {
            const int iw = P.free_of[t[w]];
            if (iw >= 0)
              trips.emplace_back(iv, iw, wa * mk::tangent_2d(p, P.b[e][2 * v], P.b[e][2 * v + 1], P.b[e][2 * w], P.b[e][2 * w + 1]));
          }
      }
    }
  }
  if (R)
    for (int i = 0; i < P.nfree; ++i) (*R)[i] -= P.load[i];
  for (size_t v = 0; v < A.size(); ++v)
    if (P.free_of[v] >= 0) merit -= P.load[P.free_of[v]] * A[v];
  if (K) {
    K->resize(P.nfree, P.nfree);
    K->setFromTriplets(trips.begin(), trips.end());
  }
  if (frac_above) *frac_above = inmag ? static_cast<double>(above) / inmag : 0.0;
  return merit;
}

double norm(const std::vector<double>& v) {
  double s = 0;
  for (double x : v) s += x * x;
  return std::sqrt(s);
}

Run planar_run(int n, const BHLaw* law, const std::string& name) {
  Planar P = planar_mesh(n, law);
  std::vector<double> A(P.x.size(), 0.0), Aex(P.x.size());
  for (size_t v = 0; v < P.x.size(); ++v) {
    Aex[v] = A_ex(P.x[v], P.y[v]);
    if (P.free_of[v] < 0) A[v] = Aex[v];
  }
  const double ref = norm(P.load);
  std::vector<double> R;
  Eigen::SparseMatrix<double> K;
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
  int it = 0;
  double res = 1;
  for (; it < 60; ++it) {
    const double m0 = planar_assemble(P, A, &R, &K);
    res = norm(R) / ref;
    if (res < 1e-11) break;
    if (it == 0) ldlt.analyzePattern(K);
    ldlt.factorize(K);
    Eigen::VectorXd r(P.nfree);
    for (int i = 0; i < P.nfree; ++i) r[i] = -R[i];
    const Eigen::VectorXd d = ldlt.solve(r);
    double slope = 0;
    for (int i = 0; i < P.nfree; ++i) slope += R[i] * d[i];
    double t = 1;
    std::vector<double> At = A;
    for (int ls = 0; ls < 40; ++ls, t *= 0.5) {
      for (size_t v = 0; v < A.size(); ++v)
        if (P.free_of[v] >= 0) At[v] = A[v] + t * d[P.free_of[v]];
      const double m1 = planar_assemble(P, At, nullptr, nullptr);
      if (m1 <= m0 + 1e-4 * t * slope) break;
      // at round-off level the merit no longer decides; accept a step that reduces the residual
      std::vector<double> Rt;
      planar_assemble(P, At, &Rt, nullptr);
      if (norm(Rt) < norm(R) && std::fabs(m1 - m0) < 1e-12 * std::fabs(m0)) break;
    }
    A = At;
  }
  Run out{2.0 / n, 0, 0, it, 0, res < 1e-11};
  check(res < 1e-11, "planar " + name + " n=" + std::to_string(n) + ": Newton converges (relative residual " +
                         std::to_string(res) + " after " + std::to_string(it) + " iterations)");
  const double m_h = planar_assemble(P, A, nullptr, nullptr, &out.frac_above);
  const double m_i = planar_assemble(P, Aex, nullptr, nullptr);
  out.gap = m_i - m_h;
  double e2 = 0, r2 = 0;
  for (size_t e = 0; e < P.tri.size(); ++e) {
    const auto& t = P.tri[e];
    double Bh[2] = {0, 0};
    for (int v = 0; v < 3; ++v) {
      Bh[0] += A[t[v]] * P.b[e][2 * v];
      Bh[1] += A[t[v]] * P.b[e][2 * v + 1];
    }
    for (const auto& q : kQ) {
      const double xq = q[0] * P.x[t[0]] + q[1] * P.x[t[1]] + q[2] * P.x[t[2]];
      const double yq = q[0] * P.y[t[0]] + q[1] * P.y[t[1]] + q[2] * P.y[t[2]];
      double Be[2];
      B_ex2(xq, yq, Be);
      e2 += q[3] * P.area[e] * ((Bh[0] - Be[0]) * (Bh[0] - Be[0]) + (Bh[1] - Be[1]) * (Bh[1] - Be[1]));
      r2 += q[3] * P.area[e] * (Be[0] * Be[0] + Be[1] * Be[1]);
    }
  }
  out.err = std::sqrt(e2 / r2);
  return out;
}

// ======================================================================================================== 3D
// background B_bg = grad(B0 z + G (x^2 + y^2 - 2 z^2) / 2) = (G x, G y, B0 - 2 G z): harmonic potential
const double kB0 = 1.2, kG3 = 0.4;
void bg3(const mfem::Vector& X, double B[3]) {
  B[0] = kG3 * X(0);
  B[1] = kG3 * X(1);
  B[2] = kB0 - 2 * kG3 * X(2);
}
// u = a (sin(ky) cos(kz), sin(kz) cos(kx), sin(kx) cos(ky)); curl u in closed form
const double kA3 = -0.3, kK3 = 1.5707963267948966;
void u_ex3(const mfem::Vector& X, mfem::Vector& U) {
  const double x = X(0), y = X(1), z = X(2), k = kK3;
  U.SetSize(3);
  U(0) = kA3 * std::sin(k * y) * std::cos(k * z);
  U(1) = kA3 * std::sin(k * z) * std::cos(k * x);
  U(2) = kA3 * std::sin(k * x) * std::cos(k * y);
}
void curl_u_ex3(const mfem::Vector& X, double C[3]) {
  const double x = X(0), y = X(1), z = X(2), k = kK3;
  C[0] = kA3 * (-k * std::sin(k * x) * std::sin(k * y) - k * std::cos(k * z) * std::cos(k * x));
  C[1] = kA3 * (-k * std::sin(k * y) * std::sin(k * z) - k * std::cos(k * x) * std::cos(k * y));
  C[2] = kA3 * (-k * std::sin(k * z) * std::sin(k * x) - k * std::cos(k * y) * std::cos(k * z));
}
const double kEps = 0.1 * nu_vac;  // the gauge mass of the manufactured problem (any positive value)
const int kMag = 2;               // attribute of the magnetic block

// H of the total field of the exact solution, from the law's H(|B|): the load's integrand
class TotalH : public mfem::VectorCoefficient {
 public:
  explicit TotalH(const BHLaw* law) : mfem::VectorCoefficient(3), law_(law) {}
  void Eval(mfem::Vector& V, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
    T.SetIntPoint(&ip);
    mfem::Vector X(3);
    T.Transform(ip, X);
    double Bb[3], C[3];
    bg3(X, Bb);
    curl_u_ex3(X, C);
    V.SetSize(3);
    double Bt[3], bt2 = 0;
    for (int i = 0; i < 3; ++i) {
      Bt[i] = Bb[i] + C[i];
      bt2 += Bt[i] * Bt[i];
    }
    const double bt = std::sqrt(bt2);
    const double s = T.Attribute == kMag ? law_->H(bt) / bt : nu_vac;
    for (int i = 0; i < 3; ++i) V(i) = s * Bt[i];
  }

 private:
  const BHLaw* law_;
};

// F of the kernels at curl x (the residual's coefficient, as the 3D engine's NuBCoefficient)
class KernelFlux : public mfem::VectorCoefficient {
 public:
  KernelFlux(const mfem::GridFunction& x, const BHLaw* law) : mfem::VectorCoefficient(3), x_(x), law_(law) {}
  void Eval(mfem::Vector& V, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
    T.SetIntPoint(&ip);
    V.SetSize(3);
    x_.GetCurl(T, V);
    double F[3];
    if (T.Attribute == kMag) {
      mfem::Vector X(3);
      T.Transform(ip, X);
      double Bb[3];
      bg3(X, Bb);
      mk::flux_3d(law_, 0.0, V.GetData(), V.Norml2(), Bb, F);
    } else {
      mk::flux_3d(nullptr, nu_vac, V.GetData(), V.Norml2(), nullptr, F);
    }
    for (int i = 0; i < 3; ++i) V(i) = F[i];
  }

 private:
  const mfem::GridFunction& x_;
  const BHLaw* law_;
};

class KernelTangent : public mfem::MatrixCoefficient {
 public:
  KernelTangent(const mfem::GridFunction& x, const BHLaw* law) : mfem::MatrixCoefficient(3), x_(x), law_(law) {}
  void Eval(mfem::DenseMatrix& K, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
    T.SetIntPoint(&ip);
    mfem::Vector c(3);
    x_.GetCurl(T, c);
    double Kk[3][3];
    if (T.Attribute == kMag) {
      mfem::Vector X(3);
      T.Transform(ip, X);
      double Bb[3];
      bg3(X, Bb);
      mk::tangent_3d(law_, 0.0, c.GetData(), c.Norml2(), Bb, false, Kk);
    } else {
      mk::tangent_3d(nullptr, nu_vac, c.GetData(), c.Norml2(), nullptr, false, Kk);
    }
    K.SetSize(3);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) K(i, j) = Kk[i][j];
  }

 private:
  const mfem::GridFunction& x_;
  const BHLaw* law_;
};

struct Space3 {
  std::unique_ptr<mfem::Mesh> mesh;
  std::unique_ptr<mfem::ND_FECollection> fec;
  std::unique_ptr<mfem::FiniteElementSpace> fes;
  mfem::Array<int> ess;
  std::vector<int> free_of;
  int nfree = 0;
  std::unique_ptr<mfem::BilinearForm> M;
  mfem::Vector load;
};

void shift(const mfem::Vector& x, mfem::Vector& y) {
  y = x;
  y -= 1.0;
}

std::unique_ptr<Space3> space3(int n, const BHLaw* law) {
  auto S = std::make_unique<Space3>();
  S->mesh = std::make_unique<mfem::Mesh>(mfem::Mesh::MakeCartesian3D(n, n, n, mfem::Element::TETRAHEDRON, 2.0, 2.0, 2.0));
  S->mesh->Transform(shift);
  mfem::Vector c(3);
  for (int e = 0; e < S->mesh->GetNE(); ++e) {
    S->mesh->GetElementCenter(e, c);
    S->mesh->SetAttribute(e, (std::fabs(c(0)) < 0.5 && std::fabs(c(1)) < 0.5 && std::fabs(c(2)) < 0.5) ? kMag : 1);
  }
  S->mesh->SetAttributes();
  S->fec = std::make_unique<mfem::ND_FECollection>(1, 3);
  S->fes = std::make_unique<mfem::FiniteElementSpace>(S->mesh.get(), S->fec.get());
  mfem::Array<int> bdr(S->mesh->bdr_attributes.Max());
  bdr = 1;
  S->fes->GetEssentialTrueDofs(bdr, S->ess);
  const int nd = S->fes->GetVSize();
  S->free_of.assign(nd, 0);
  for (int i = 0; i < S->ess.Size(); ++i) S->free_of[S->ess[i]] = -1;
  for (int i = 0; i < nd; ++i)
    if (S->free_of[i] >= 0) S->free_of[i] = S->nfree++;
  mfem::ConstantCoefficient eps(kEps);
  S->M = std::make_unique<mfem::BilinearForm>(S->fes.get());
  S->M->AddDomainIntegrator(new mfem::VectorFEMassIntegrator(eps));
  S->M->Assemble();
  S->M->Finalize();
  // load: int H(B_tot,ex) . curl phi + eps u_ex . phi, with a rule well above the integrands' polynomial parts
  static const mfem::IntegrationRule& hi = mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 8);
  TotalH H(law);
  mfem::VectorFunctionCoefficient U(3, u_ex3);
  mfem::ScalarVectorProductCoefficient epsU(kEps, U);
  mfem::LinearForm lf(S->fes.get());
  auto* li = new mfem::VectorFEDomainLFCurlIntegrator(H);
  li->SetIntRule(&hi);
  lf.AddDomainIntegrator(li);
  auto* lm = new mfem::VectorFEDomainLFIntegrator(epsU);
  lm->SetIntRule(&hi);
  lf.AddDomainIntegrator(lm);
  lf.Assemble();
  S->load = lf;
  return S;
}

const mfem::IntegrationRule& rule3() { return mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 3); }  // 2p + 1

void residual3(const Space3& S, const mfem::GridFunction& x, const BHLaw* law, mfem::Vector& R) {
  KernelFlux F(x, law);
  mfem::LinearForm n(S.fes.get());
  auto* li = new mfem::VectorFEDomainLFCurlIntegrator(F);
  li->SetIntRule(&rule3());
  n.AddDomainIntegrator(li);
  n.Assemble();
  R = n;
  mfem::Vector Mx(R.Size());
  S.M->Mult(x, Mx);
  R += Mx;
  R -= S.load;
}

double free_norm(const Space3& S, const mfem::Vector& R) {
  double s = 0;
  for (int i = 0; i < R.Size(); ++i)
    if (S.free_of[i] >= 0) s += R(i) * R(i);
  return std::sqrt(s);
}

double merit3(const Space3& S, const mfem::GridFunction& x, const BHLaw* law, double* frac_above = nullptr) {
  double W = 0;
  long above = 0, inmag = 0;
  mfem::Vector c(3), X(3);
  for (int e = 0; e < S.mesh->GetNE(); ++e) {
    mfem::ElementTransformation* T = S.mesh->GetElementTransformation(e);
    const mfem::IntegrationRule& ir = rule3();
    for (int q = 0; q < ir.GetNPoints(); ++q) {
      const mfem::IntegrationPoint& ip = ir.IntPoint(q);
      T->SetIntPoint(&ip);
      x.GetCurl(*T, c);
      const double c2 = c * c;
      double w;
      if (T->Attribute == kMag) {
        T->Transform(ip, X);
        double Bb[3];
        bg3(X, Bb);
        w = mk::energy_density_3d(law, 0.0, c.GetData(), std::sqrt(c2), c2, Bb);
        ++inmag;
        const double Bt[3] = {Bb[0] + c(0), Bb[1] + c(1), Bb[2] + c(2)};
        if (mk::norm3(Bt) > 1.8) ++above;
      } else {
        w = mk::energy_density_3d(nullptr, nu_vac, c.GetData(), std::sqrt(c2), c2, nullptr);
      }
      W += w * ip.weight * T->Weight();
    }
  }
  mfem::Vector Mx(x.Size());
  S.M->Mult(x, Mx);
  if (frac_above) *frac_above = inmag ? static_cast<double>(above) / inmag : 0.0;
  return W + 0.5 * (x * Mx) - (S.load * x);
}

Run run3(int n, const BHLaw* law, const std::string& name) {
  std::unique_ptr<Space3> S = space3(n, law);
  mfem::FiniteElementSpace& fes = *S->fes;
  mfem::VectorFunctionCoefficient U(3, u_ex3);
  mfem::GridFunction xex(&fes), x(&fes);
  xex.ProjectCoefficient(U);
  x = 0.0;
  for (int i = 0; i < S->ess.Size(); ++i) x(S->ess[i]) = xex(S->ess[i]);
  mfem::Vector R;
  residual3(*S, xex, law, R);
  const double ref = free_norm(*S, S->load);
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
  int it = 0;
  double res = 1;
  for (; it < 60; ++it) {
    residual3(*S, x, law, R);
    res = free_norm(*S, R) / ref;
    if (res < 1e-11) break;
    KernelTangent Kc(x, law);
    mfem::ConstantCoefficient eps(kEps);
    mfem::BilinearForm a(&fes);
    auto* cc = new mfem::CurlCurlIntegrator(Kc);
    cc->SetIntRule(&rule3());
    a.AddDomainIntegrator(cc);
    a.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(eps));
    a.Assemble();
    a.Finalize();
    const mfem::SparseMatrix& A = a.SpMat();
    std::vector<Eigen::Triplet<double>> trips;
    for (int i = 0; i < A.Height(); ++i) {
      if (S->free_of[i] < 0) continue;
      for (int k = A.GetI()[i]; k < A.GetI()[i + 1]; ++k) {
        const int j = A.GetJ()[k];
        if (S->free_of[j] >= 0) trips.emplace_back(S->free_of[i], S->free_of[j], A.GetData()[k]);
      }
    }
    Eigen::SparseMatrix<double> K(S->nfree, S->nfree);
    K.setFromTriplets(trips.begin(), trips.end());
    if (it == 0) ldlt.analyzePattern(K);
    ldlt.factorize(K);
    check(ldlt.info() == Eigen::Success, "3D " + name + ": the tangent factorizes");
    Eigen::VectorXd r(S->nfree);
    for (int i = 0; i < R.Size(); ++i)
      if (S->free_of[i] >= 0) r[S->free_of[i]] = -R(i);
    const Eigen::VectorXd d = ldlt.solve(r);
    double slope = 0;
    for (int i = 0; i < R.Size(); ++i)
      if (S->free_of[i] >= 0) slope += R(i) * d[S->free_of[i]];
    const double m0 = merit3(*S, x, law);
    mfem::GridFunction xt(&fes);
    double t = 1;
    for (int ls = 0; ls < 40; ++ls, t *= 0.5) {
      xt = x;
      for (int i = 0; i < R.Size(); ++i)
        if (S->free_of[i] >= 0) xt(i) += t * d[S->free_of[i]];
      const double m1 = merit3(*S, xt, law);
      if (m1 <= m0 + 1e-4 * t * slope) break;
      mfem::Vector Rt;
      residual3(*S, xt, law, Rt);
      if (free_norm(*S, Rt) < free_norm(*S, R) && std::fabs(m1 - m0) < 1e-12 * std::fabs(m0)) break;
    }
    x = xt;
  }
  Run out{2.0 / n, 0, 0, it, 0, res < 1e-11};
  check(res < 1e-11, "3D " + name + " n=" + std::to_string(n) + ": Newton converges (relative residual " +
                         std::to_string(res) + " after " + std::to_string(it) + " iterations)");
  out.gap = merit3(*S, xex, law) - merit3(*S, x, law, &out.frac_above);
  // L2 error of curl x against curl u_ex
  double e2 = 0, r2 = 0;
  mfem::Vector c(3), X(3);
  const mfem::IntegrationRule& ir = mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 6);
  for (int e = 0; e < S->mesh->GetNE(); ++e) {
    mfem::ElementTransformation* T = S->mesh->GetElementTransformation(e);
    for (int q = 0; q < ir.GetNPoints(); ++q) {
      const mfem::IntegrationPoint& ip = ir.IntPoint(q);
      T->SetIntPoint(&ip);
      x.GetCurl(*T, c);
      T->Transform(ip, X);
      double C[3];
      curl_u_ex3(X, C);
      const double w = ip.weight * T->Weight();
      for (int i = 0; i < 3; ++i) {
        e2 += w * (c(i) - C[i]) * (c(i) - C[i]);
        r2 += w * C[i] * C[i];
      }
    }
  }
  out.err = std::sqrt(e2 / r2);
  return out;
}

// ======================================================================================================== checks
void report(const std::string& what, const std::vector<Run>& runs, size_t expected_runs, double min_err_order,
            double min_gap_order, int max_newton) {
  std::printf("%s\n      h      L2 error of B   order   merit gap   order   Newton   |B_tot| > knee\n", what.c_str());
  for (size_t i = 0; i < runs.size(); ++i) {
    const Run& r = runs[i];
    if (i == 0)
      std::printf("  %8.5f   %.4e      -     %.4e     -     %3d     %.2f\n", r.h, r.err, r.gap, r.newton, r.frac_above);
    else
      std::printf("  %8.5f   %.4e   %5.2f    %.4e  %5.2f    %3d     %.2f\n", r.h, r.err,
                  std::log(runs[i - 1].err / r.err) / std::log(runs[i - 1].h / r.h), r.gap,
                  std::log(runs[i - 1].gap / r.gap) / std::log(runs[i - 1].h / r.h), r.newton, r.frac_above);
  }
  check(runs.size() == expected_runs, what + ": every mesh was solved (" + std::to_string(runs.size()) + " of " +
                                          std::to_string(expected_runs) + ")");
  for (size_t i = 0; i < runs.size(); ++i) {
    const Run& r = runs[i];
    check(r.gap > 0, what + ": the merit of the discrete solution lies below the merit of the interpolant");
    check(r.newton <= max_newton, what + ": Newton needs at most " + std::to_string(max_newton) + " iterations (took " +
                                      std::to_string(r.newton) + ")");
    check(r.frac_above > 0.1 && r.frac_above < 0.9,
          what + ": the total field passes through the knee in the block (a premise of the test)");
    if (i + 1 < runs.size() && i + 2 >= runs.size() - 1) {  // the last two refinements
      const Run& s = runs[i + 1];
      const double oe = std::log(r.err / s.err) / std::log(r.h / s.h), og = std::log(r.gap / s.gap) / std::log(r.h / s.h);
      check(oe >= min_err_order, what + ": order of the field error " + std::to_string(oe) + " >= " + std::to_string(min_err_order));
      check(og >= min_gap_order, what + ": order of the merit gap " + std::to_string(og) + " >= " + std::to_string(min_gap_order));
    }
  }
}

}  // namespace

int main() {
  std::unique_ptr<BHLaw> knee = knee_law(), table = table_law();
  for (auto [law, name, max_newton] : {std::tuple<const BHLaw*, std::string, int>{knee.get(), "knee(mu_r=50, B_sat=1.8 T)", 25},
                                       {table.get(), "table", 12}}) {
    std::vector<Run> runs;
    // a law whose Newton fails or exceeds its bound has failed already: finer meshes would only take long
    for (int n : {8, 16, 32, 64}) {
      runs.push_back(planar_run(n, law, name));
      if (!runs.back().converged || runs.back().newton > max_newton) break;
    }
    report("planar, P1, 2D kernel form, " + name, runs, 4, 0.85, 1.7, max_newton);
  }
  for (auto [law, name, max_newton] : {std::tuple<const BHLaw*, std::string, int>{knee.get(), "knee(mu_r=50, B_sat=1.8 T)", 25},
                                       {table.get(), "table", 12}}) {
    std::vector<Run> runs;
    for (int n : {4, 8, 16}) {
      runs.push_back(run3(n, law, name));
      if (!runs.back().converged || runs.back().newton > max_newton) break;
    }
    report("3D, Nedelec order 1, 3D kernel form, " + name, runs, 3, 0.8, 1.6, max_newton);
  }
  std::printf("manufactured solution: %d failed\n", failures);
  return failures == 0 ? 0 : 1;
}
