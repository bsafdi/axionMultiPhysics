// The two-stage definiteness guard of thin layers in 3D (ctest runs it on 1 and 2 ranks):
//  - stage 1 against the test's own element eigenvalues (MFEM's curl-curl element matrix, the test's face quadrature
//    of (n . curl)^2, Eigen's symmetric eigensolver on the range of K_K), two surfaces of different thickness;
//    rho is linear in d and, on the similar elements of the unjittered lattice, inversely proportional to h;
//  - stage 2 against the largest generalized eigenvalue of (N, A_plus) by a dense solver (one rank, ND orders 1, 2),
//    and on any number of ranks against the definiteness boundary itself: CG on A_plus - t N converges at
//    t = 0.9 / lambda and meets negative curvature at t = 1.1 / lambda; lambda <= rho_max (a theorem);
//  - the rule: pass below rho = 1 without stage 2, refuse at lambda >= 0.95, warn above 0.5; a mesh sequence through
//    rho = 1 (one mesh passes stage 1, its refinement needs stage 2), and a thickness that is refused;
//  - the rule fails closed: a stage 2 whose value is not finite, or that did not converge (a Lanczos run stopped
//    early gives a lower bound of lambda_max), is refused, mocked and on the real problem (a broken solve).
// Units mu0 = 1 (nu0 = 1); sides vacuum, so N carries (d/2)(1 - 1/mu_r) and A_plus the jump term 1/P,
// P = (mu_r - 1) d. Each tolerance states its origin where it is defined.
#include <limits>
#include <map>

#include <Eigen/Dense>

#include "axionmultiphysics/core.hpp"
#include "thin_surface3d_test_util.hpp"

using namespace ts3t;

#if defined(MFEM_USE_MPI)
namespace s3 = axmp::surface3d;

namespace {

// two eigensolvers on the same element matrices: measured 4e-15 at most (ND1, ND2), bound ten times the round-off of
// an eigenvalue of a 20 x 20 matrix with a 1e-9 null-space cut, 1e-12
const double kStage1Rel = 1e-12;
// the Lanczos stopping rule (Ritz residual below 1e-4 lambda) places an eigenvalue within 1e-4 lambda of the Ritz
// value (measured 8e-9 against the dense solver)
const double kStage2Rel = 1e-4;

BoxSpec plate_spec(int n, double jitter, unsigned seed) {
  BoxSpec s;
  s.n = n;
  s.seed = seed;
  s.jitter = jitter;
  s.groups = {{10, {plate_x(n, n / 2, n / 4, 3 * n / 4)}}};
  return s;
}

struct Ref1 {
  double rho = 0, hpd = 1e300, cmin = 1e300, cmax = 0;
  long elements = 0;
};

// rho_K = lambda_max(K_K^+ N_K) of every local element with faces on surfaces, by the test's own route.
Ref1 stage1_reference(mfem::ParFiniteElementSpace& fes, const std::vector<s3::LocalPair>& pairs,
                      const std::vector<double>& thickness) {
  mfem::ParMesh& pm = *fes.GetParMesh();
  std::map<int, std::vector<std::pair<int, int>>> faces_of;  // element -> (boundary element, surface)
  for (const s3::LocalPair& p : pairs) {
    faces_of[p.elem_plus].push_back({p.bdr_plus, p.surface});
    faces_of[p.elem_minus].push_back({p.bdr_minus, p.surface});
  }
  mfem::ConstantCoefficient one(1.0);
  mfem::CurlCurlIntegrator cci(one);
  Ref1 r;
  for (auto& kv : faces_of) {
    const int e = kv.first;
    const mfem::FiniteElement& fe = *fes.GetFE(e);
    const int nd = fe.GetDof();
    mfem::ElementTransformation* T = pm.GetElementTransformation(e);
    mfem::DenseMatrix K, curl(nd, 3);
    cci.AssembleElementMatrix(fe, *T, K);
    Eigen::MatrixXd Ke(nd, nd), Ne = Eigen::MatrixXd::Zero(nd, nd);
    for (int i = 0; i < nd; ++i)
      for (int j = 0; j < nd; ++j) Ke(i, j) = 0.5 * (K(i, j) + K(j, i));
    double vol = 0;
    const mfem::IntegrationRule& irv = mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 4);
    for (int q = 0; q < irv.GetNPoints(); ++q) {
      T->SetIntPoint(&irv.IntPoint(q));
      vol += irv.IntPoint(q).weight * T->Weight();
    }
    mfem::Array<int> ev, bv;
    pm.GetElementVertices(e, ev);
    double hmin = 1e300, dmax = 0;
    for (auto& fs : kv.second) {
      const double d = thickness[fs.second];
      dmax = std::max(dmax, d);
      mfem::IsoparametricTransformation Tb;
      pm.GetBdrElementTransformation(fs.first, &Tb);
      pm.GetBdrElementVertices(fs.first, bv);
      const mfem::IntegrationRule& ir = mfem::IntRules.Get(mfem::Geometry::TRIANGLE, 2 * fes.GetMaxElementOrder() + 1);
      double area = 0;
      for (int q = 0; q < ir.GetNPoints(); ++q) {
        const mfem::IntegrationPoint& ip = ir.IntPoint(q);
        Tb.SetIntPoint(&ip);
        const mfem::DenseMatrix& J = Tb.Jacobian();
        const double a[3] = {J(0, 0), J(1, 0), J(2, 0)}, b[3] = {J(0, 1), J(1, 1), J(2, 1)};
        double n[3];
        cross3(a, b, n);
        const double s = std::sqrt(dot3(n, n));
        for (int k = 0; k < 3; ++k) n[k] /= s;
        const double w = ip.weight * Tb.Weight();
        area += w;
        const mfem::IntegrationPoint vip = tri_to_tet(ip, bv, ev);
        T->SetIntPoint(&vip);
        fe.CalcPhysCurlShape(*T, curl);
        Eigen::VectorXd g(nd);
        for (int i = 0; i < nd; ++i) g(i) = curl(i, 0) * n[0] + curl(i, 1) * n[1] + curl(i, 2) * n[2];
        Ne += (0.5 * d * w) * g * g.transpose();
      }
      hmin = std::min(hmin, 3 * vol / area / d);
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Ke);
    const Eigen::VectorXd& lam = es.eigenvalues();
    const double lmax = lam.maxCoeff();
    std::vector<int> keep;
    for (int i = 0; i < nd; ++i)
      if (lam(i) > 1e-9 * lmax) keep.push_back(i);
    Eigen::MatrixXd Z(nd, keep.size());
    for (size_t j = 0; j < keep.size(); ++j) Z.col(j) = es.eigenvectors().col(keep[j]) / std::sqrt(lam(keep[j]));
    Eigen::MatrixXd C = Z.transpose() * Ne * Z;
    C = 0.5 * (C + C.transpose());
    const double rho = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(C).eigenvalues().maxCoeff();
    r.rho = std::max(r.rho, rho);
    r.hpd = std::min(r.hpd, hmin);
    const double c = rho * hmin;  // rho h_perp / d (the element's own smallest)
    r.cmin = std::min(r.cmin, c);
    r.cmax = std::max(r.cmax, c);
    ++r.elements;
  }
  r.rho = gmax(r.rho);
  r.hpd = gmin(r.hpd);
  r.cmin = gmin(r.cmin);
  r.cmax = gmax(r.cmax);
  r.elements = gsuml(r.elements);
  return r;
}

void stage1() {
  BoxSpec s;
  s.n = 8;
  s.seed = 201;
  s.jitter = 0.2;
  s.groups = {{10, {plate_x(8, 4, 2, 6)}}, {12, box_shell(1, 7)}};
  auto S = make_setup(s, 2);
  for (int p = 1; p <= 2; ++p) {
    mfem::ND_FECollection fc(p, 3);
    mfem::ParFiniteElementSpace fes(S->pm1.get(), &fc);
    const std::vector<double> d = {0.004, 0.006};
    const s3::GuardStage1 g = s3::guard_stage1(fes, S->pairs, d);
    const Ref1 r = stage1_reference(fes, S->pairs, d);
    check_all(std::fabs(g.rho_max - r.rho) <= kStage1Rel * r.rho, "stage 1, ND%d: rho_max %.12g, reference %.12g", p,
              g.rho_max, r.rho);
    check_all(std::fabs(g.min_h_perp_over_d - r.hpd) <= 1e-12 * r.hpd,
              "stage 1, ND%d: min_h_perp_over_d %.12g, reference %.12g", p, g.min_h_perp_over_d, r.hpd);
    check_all(g.elements == r.elements, "stage 1, ND%d: %ld elements, reference %ld", p, g.elements, r.elements);
    const std::vector<double> d2 = {0.008, 0.012};
    const s3::GuardStage1 g2 = s3::guard_stage1(fes, S->pairs, d2);
    check_all(std::fabs(g2.rho_max - 2 * g.rho_max) <= 1e-10 * g.rho_max &&
                  std::fabs(2 * g2.min_h_perp_over_d - g.min_h_perp_over_d) <= 1e-12 * g.min_h_perp_over_d,
              "stage 1, ND%d: rho is not linear in d (%.12g at twice the thickness, %.12g)", p, g2.rho_max, g.rho_max);
    note("  stage 1 ND%d: rho_max %.6g (reference %.6g, relative %.1e), min h_perp/d %.4g, %ld elements, "
         "rho h_perp/d in [%.3f, %.3f]", p, g.rho_max, r.rho, std::fabs(g.rho_max - r.rho) / r.rho,
         g.min_h_perp_over_d, g.elements, r.cmin, r.cmax);
  }
  // the similar elements of the unjittered lattice: rho doubles with the refinement
  double rho_prev = 0, hpd_prev = 0;
  for (int n : {4, 8}) {
    auto T = make_setup(plate_spec(n, 0.0, 202), 1);
    mfem::ND_FECollection fc(2, 3);
    mfem::ParFiniteElementSpace fes(T->pm1.get(), &fc);
    const s3::GuardStage1 g = s3::guard_stage1(fes, T->pairs, {0.01});
    if (n == 8)
      check_all(std::fabs(g.rho_max - 2 * rho_prev) <= 1e-9 * g.rho_max &&
                    std::fabs(2 * g.min_h_perp_over_d - hpd_prev) <= 1e-12 * hpd_prev,
                "stage 1: rho %.12g at n = 8 is not twice %.12g at n = 4", g.rho_max, rho_prev);
    rho_prev = g.rho_max;
    hpd_prev = g.min_h_perp_over_d;
  }
}

// One guard problem: A_plus = curl-curl + gauge mass + jump term (eliminated on the outer boundary), N = the sides'
// normal terms, the AMS-PCG solve of A_plus.
struct Problem {
  std::unique_ptr<Setup> S;
  std::unique_ptr<mfem::ND_FECollection> fc;
  std::unique_ptr<mfem::ParFiniteElementSpace> fes;
  std::unique_ptr<mfem::HypreParMatrix> A, N;
  mfem::Array<int> ess;
  std::unique_ptr<mfem::HypreAMS> ams;
  std::unique_ptr<mfem::HyprePCG> pcg;
  double d = 0, mur = 1000;
  void build(const BoxSpec& spec, int p, double thickness) {
    d = thickness;
    S = make_setup(spec, 1);
    fc = std::make_unique<mfem::ND_FECollection>(p, 3);
    fes = std::make_unique<mfem::ParFiniteElementSpace>(S->pm1.get(), fc.get());
    mfem::Array<int> m(S->pm1->bdr_attributes.Max());
    m = 0;
    m[901 - 1] = 1;
    fes->GetEssentialTrueDofs(m, ess);
    const double h = 1.0 / spec.n;
    mfem::ConstantCoefficient one(1.0), eps(1e-6 / (h * h));
    const double P = (mur - 1) * d;
    mfem::ParBilinearForm a(fes.get());
    a.AddDomainIntegrator(new mfem::CurlCurlIntegrator(one));
    a.AddDomainIntegrator(new mfem::VectorFEMassIntegrator(eps));
    a.Assemble();
    s3::PairCoefficients ca;
    ca.jump = {1.0 / P};
    ca.normal_plus = {0.0};
    ca.normal_minus = {0.0};
    s3::add_pair_form(*fes, S->pairs, ca, a.SpMat());
    a.Finalize();
    A.reset(a.ParallelAssemble());
    delete A->EliminateRowsCols(ess);
    mfem::ParBilinearForm nf(fes.get());
    nf.Assemble();
    s3::PairCoefficients cn;
    cn.jump = {0.0};
    cn.normal_plus = cn.normal_minus = {0.5 * d * (1 - 1 / mur)};
    s3::add_pair_form(*fes, S->pairs, cn, nf.SpMat());
    nf.Finalize();
    N.reset(nf.ParallelAssemble());
    ams = std::make_unique<mfem::HypreAMS>(*A, fes.get());
    ams->SetPrintLevel(0);
    pcg = std::make_unique<mfem::HyprePCG>(*A);
    pcg->SetTol(1e-12);
    pcg->SetMaxIter(3000);
    pcg->SetPrintLevel(0);
    pcg->SetPreconditioner(*ams);
  }
  std::function<void(const mfem::Vector&, mfem::Vector&)> solver() {
    return [this](const mfem::Vector& b, mfem::Vector& x) {
      mfem::Vector bb(b);
      for (int i : ess) bb(i) = 0.0;
      x.SetSize(bb.Size());
      x = 0.0;
      pcg->Mult(bb, x);
      for (int i : ess) x(i) = 0.0;
    };
  }
  s3::GuardStage2 stage2() { return s3::guard_stage2(*A, *N, ess, solver()); }
};

// CG on (A - t N) restricted to the free DOFs, preconditioned by AMS(A): +1 converged, -1 negative curvature, 0 neither.
int cg_definite(Problem& P, double t, int maxit) {
  const int n = P.A->Height();
  auto op = [&](const mfem::Vector& x, mfem::Vector& y) {
    mfem::Vector xf(x), Nx(n);
    for (int i : P.ess) xf(i) = 0.0;
    P.A->Mult(xf, y);
    P.N->Mult(xf, Nx);
    y.Add(-t, Nx);
    for (int i : P.ess) y(i) = 0.0;
  };
  auto pc = [&](const mfem::Vector& r, mfem::Vector& z) {
    mfem::Vector rf(r);
    for (int i : P.ess) rf(i) = 0.0;
    z.SetSize(n);
    z = 0.0;
    P.ams->Mult(rf, z);
    for (int i : P.ess) z(i) = 0.0;
  };
  mfem::Vector b(n), x(n), r(n), z(n), p(n), Ap(n);
  b.Randomize(500 + rank());
  for (int i : P.ess) b(i) = 0.0;
  x = 0.0;
  r = b;
  pc(r, z);
  p = z;
  double nom = gsum(r * z);
  const double stop = 1e-16 * nom;
  for (int it = 0; it < maxit; ++it) {
    op(p, Ap);
    const double den = gsum(p * Ap);
    if (!(den > 0)) return -1;
    const double al = nom / den;
    x.Add(al, p);
    r.Add(-al, Ap);
    pc(r, z);
    const double nn = gsum(r * z);
    if (!(nn > 0)) return -1;
    if (nn <= stop) return 1;
    p *= nn / nom;
    p += z;
    nom = nn;
  }
  return 0;
}

void stage2() {
  for (int p = 1; p <= 2; ++p) {
    Problem P;
    P.build(plate_spec(4, 0.2, 211), p, 0.05);
    const s3::GuardStage2 g = P.stage2();
    const s3::GuardStage1 g1 = s3::guard_stage1(*P.fes, P.S->pairs, {P.d});
    check_all(g.lambda_max > 0 && g.lambda_max <= g1.rho_max * (1 + 1e-6),
              "stage 2, ND%d: lambda %.6g is not in (0, rho_max = %.6g]", p, g.lambda_max, g1.rho_max);
    if (nranks() == 1) {  // the dense reference
      mfem::SparseMatrix As, Ns;
      P.A->MergeDiagAndOffd(As);
      P.N->MergeDiagAndOffd(Ns);
      std::vector<char> is_ess(As.Height(), 0);
      for (int i : P.ess) is_ess[i] = 1;
      std::vector<int> fr;
      for (int i = 0; i < As.Height(); ++i)
        if (!is_ess[i]) fr.push_back(i);
      std::vector<int> pos(As.Height(), -1);
      for (size_t k = 0; k < fr.size(); ++k) pos[fr[k]] = static_cast<int>(k);
      const int m = static_cast<int>(fr.size());
      Eigen::MatrixXd Ad = Eigen::MatrixXd::Zero(m, m), Nd = Eigen::MatrixXd::Zero(m, m);
      auto fill = [&](const mfem::SparseMatrix& S, Eigen::MatrixXd& D) {
        const int* I = S.GetI();
        const int* J = S.GetJ();
        const double* V = S.GetData();
        for (int i = 0; i < S.Height(); ++i)
          for (int k = I[i]; k < I[i + 1]; ++k)
            if (pos[i] >= 0 && pos[J[k]] >= 0) D(pos[i], pos[J[k]]) += V[k];
      };
      fill(As, Ad);
      fill(Ns, Nd);
      Ad = 0.5 * (Ad + Ad.transpose());
      Nd = 0.5 * (Nd + Nd.transpose());
      Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(Nd, Ad);
      const double lam = es.eigenvalues().maxCoeff();
      const double rel = std::fabs(g.lambda_max - lam) / lam;
      check_all(rel <= kStage2Rel, "stage 2, ND%d: lambda %.8g, dense %.8g (relative %.3e)", p, g.lambda_max, lam,
                rel);
      note("  stage 2 ND%d (%d free DOFs): lambda %.8g in %d steps, dense %.8g (relative %.2e); rho_max %.6g", p, m,
           g.lambda_max, g.steps, lam, rel, g1.rho_max);
    }
    if (p == 1) {  // fail closed on the real problem, on any number of ranks
      // two Lanczos steps do not converge: a lower bound of lambda, flagged, and refused at any rho >= 1
      const s3::GuardStage2 two = s3::guard_stage2(*P.A, *P.N, P.ess, P.solver(), 1e-4, 2);
      check_all(g.converged && !two.converged && two.steps == 2 && two.lambda_max > 0 &&
                    two.lambda_max <= g.lambda_max * (1 + 1e-9),
                "stage 2, ND1: two steps: converged %d (full run %d), %d steps, lambda %.8g (full %.8g)", two.converged,
                g.converged, two.steps, two.lambda_max, g.lambda_max);
      const s3::GuardDecision d2 = s3::guard_decide(
          1.5, [&]() { return s3::guard_stage2(*P.A, *P.N, P.ess, P.solver(), 1e-4, 2); });
      check_all(d2.verdict == s3::GuardVerdict::refuse && d2.stage2_failed,
                "stage 2, ND1: an unconverged run gives verdict %d, failed %d (expected a refusal)",
                static_cast<int>(d2.verdict), d2.stage2_failed);
      // a solve that breaks down (NaN): the iteration stops with a value that is not finite, and the rule refuses
      auto broken = [](const mfem::Vector& b, mfem::Vector& x) {
        x.SetSize(b.Size());
        x = std::numeric_limits<double>::quiet_NaN();
      };
      const s3::GuardStage2 bad = s3::guard_stage2(*P.A, *P.N, P.ess, broken);
      check_all(!bad.converged && std::isnan(bad.lambda_max) && bad.steps == 1,
                "stage 2, ND1: a broken solve: converged %d, lambda %g after %d steps (expected NaN after 1)",
                bad.converged, bad.lambda_max, bad.steps);
      const s3::GuardDecision db = s3::guard_decide(1.5, [&]() { return s3::guard_stage2(*P.A, *P.N, P.ess, broken); });
      check_all(db.verdict == s3::GuardVerdict::refuse && db.stage2_failed,
                "stage 2, ND1: a broken solve gives verdict %d, failed %d (expected a refusal)",
                static_cast<int>(db.verdict), db.stage2_failed);
      note("  stage 2 ND1: two steps: lambda %.8g (a lower bound of %.8g), not converged, refused; a broken solve: "
           "lambda %g, refused", two.lambda_max, g.lambda_max, bad.lambda_max);
    }
    if (p == 2) {  // the definiteness boundary, on any number of ranks
      const int below = cg_definite(P, 0.9 / g.lambda_max, 3000);
      const int above = cg_definite(P, 1.1 / g.lambda_max, 3000);
      check_all(below == 1, "stage 2: CG on A_plus - (0.9 / lambda) N did not converge (%d)", below);
      check_all(above == -1, "stage 2: CG on A_plus - (1.1 / lambda) N met no negative curvature (%d)", above);
      note("  stage 2 ND2 on %d rank(s): lambda %.8g (%d steps); CG at 0.9/lambda %s, at 1.1/lambda %s", nranks(),
           g.lambda_max, g.steps, below == 1 ? "converges" : "fails", above == -1 ? "indefinite" : "not indefinite");
    }
  }
}

void rule() {
  int calls = 0;
  auto st = [&](double lam) {
    return [&calls, lam]() {
      ++calls;
      return lam;
    };
  };
  struct Case { double rho, lam; s3::GuardVerdict v; bool ran; };
  const Case cases[] = {{0.0, 9, s3::GuardVerdict::pass, false},   {0.999999, 9, s3::GuardVerdict::pass, false},
                        {1.0, 0.3, s3::GuardVerdict::pass, true},  {1.7, 0.5, s3::GuardVerdict::pass, true},
                        {1.7, 0.5000001, s3::GuardVerdict::warn, true}, {3.0, 0.9499999, s3::GuardVerdict::warn, true},
                        {3.0, 0.95, s3::GuardVerdict::refuse, true}, {3.0, 2.0, s3::GuardVerdict::refuse, true}};
  for (const Case& c : cases) {
    calls = 0;
    const s3::GuardDecision d = s3::guard_decide(c.rho, st(c.lam));
    check_all(d.verdict == c.v && d.stage2_ran == c.ran && calls == (c.ran ? 1 : 0) && d.rho_max == c.rho &&
                  d.lambda == (c.ran ? c.lam : -1.0),
              "rule: rho %.7g, lambda %.7g: verdict %d (expected %d), stage 2 ran %d (expected %d), called %d times",
              c.rho, c.lam, static_cast<int>(d.verdict), static_cast<int>(c.v), d.stage2_ran, c.ran, calls);
  }
  // fail closed: a value that is not finite is refused, whatever its sign
  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  for (double lam : {nan, inf, -inf}) {
    calls = 0;
    const s3::GuardDecision d = s3::guard_decide(1.5, st(lam));
    check_all(d.verdict == s3::GuardVerdict::refuse && d.stage2_ran && d.stage2_failed && calls == 1,
              "rule: rho 1.5, lambda %g: verdict %d (expected a refusal), failed %d, called %d times", lam,
              static_cast<int>(d.verdict), d.stage2_failed, calls);
  }
  // with the full stage-2 result: an unconverged run is refused whatever its (lower-bound) value
  struct Full { double lam; bool converged; s3::GuardVerdict v; bool failed; };
  const Full full[] = {{0.3, true, s3::GuardVerdict::pass, false},  {0.7, true, s3::GuardVerdict::warn, false},
                       {0.97, true, s3::GuardVerdict::refuse, false}, {0.3, false, s3::GuardVerdict::refuse, true},
                       {0.97, false, s3::GuardVerdict::refuse, true}, {nan, true, s3::GuardVerdict::refuse, true}};
  for (const Full& c : full) {
    calls = 0;
    s3::GuardStage2 g;
    g.lambda_max = c.lam;
    g.converged = c.converged;
    const s3::GuardDecision d = s3::guard_decide(1.5, std::function<s3::GuardStage2()>([&]() {
                                                   ++calls;
                                                   return g;
                                                 }));
    check_all(d.verdict == c.v && d.stage2_failed == c.failed && calls == 1,
              "rule: lambda %g, converged %d: verdict %d (expected %d), failed %d (expected %d)", c.lam, c.converged,
              static_cast<int>(d.verdict), static_cast<int>(c.v), d.stage2_failed, c.failed);
  }
}

// A mesh sequence through rho = 1: at a fixed thickness the lattice mesh n = 4 passes stage 1 (rho 0.6), its
// refinement n = 8 (rho 1.2) needs stage 2 and passes it with a warning; at n = 4 a thickness with lambda = 1.1 is
// refused.
void sequence() {
  Problem P4;
  P4.build(plate_spec(4, 0.0, 221), 2, 0.01);
  const s3::GuardStage1 a = s3::guard_stage1(*P4.fes, P4.S->pairs, {P4.d});
  const double d = 0.01 * 0.6 / a.rho_max;
  for (int n : {4, 8}) {
    Problem P;
    P.build(plate_spec(n, 0.0, 221), 2, d);
    const s3::GuardStage1 g = s3::guard_stage1(*P.fes, P.S->pairs, {d});
    double lam = -1;
    const s3::GuardDecision dec = s3::guard_decide(g.rho_max, [&]() { return lam = P.stage2().lambda_max; });
    if (n == 4) {
      check_all(dec.verdict == s3::GuardVerdict::pass && !dec.stage2_ran,
                "sequence n = 4: rho %.4g: verdict %d, stage 2 ran %d (expected pass without stage 2)", g.rho_max,
                static_cast<int>(dec.verdict), dec.stage2_ran);
    } else {
      check_all(g.rho_max > 1.0 && dec.stage2_ran, "sequence n = 8: rho %.4g, stage 2 ran %d", g.rho_max,
                dec.stage2_ran);
      // stage 1 alone would refuse this mesh; stage 2 accepts it (a warning above 0.5)
      check_all(lam > 0 && lam < 0.95 &&
                    dec.verdict == (lam > 0.5 ? s3::GuardVerdict::warn : s3::GuardVerdict::pass),
                "sequence n = 8: lambda %.4g, verdict %d (expected acceptance by stage 2)", lam,
                static_cast<int>(dec.verdict));
    }
    note("  sequence n = %d, d = %.4g: rho %.4g, lambda %.4g, verdict %d", n, d, g.rho_max, lam,
         static_cast<int>(dec.verdict));
  }
  // refused: lambda(d) is linear in d
  const double lam4 = P4.stage2().lambda_max;
  Problem R;
  R.build(plate_spec(4, 0.0, 221), 2, 0.01 * 1.1 / lam4);
  const s3::GuardStage1 g = s3::guard_stage1(*R.fes, R.S->pairs, {R.d});
  double lam = -1;
  const s3::GuardDecision dec = s3::guard_decide(g.rho_max, [&]() { return lam = R.stage2().lambda_max; });
  // lambda is nearly linear in d (the jump term 1/P in A_plus also depends on d): about 1.1 here
  check_all(dec.verdict == s3::GuardVerdict::refuse && lam >= 0.95,
            "refusal: lambda %.4g (expected about 1.1), verdict %d", lam, static_cast<int>(dec.verdict));
  note("  refusal at n = 4, d = %.4g: rho %.4g, lambda %.4g", R.d, g.rho_max, lam);
}

}  // namespace
#endif

int main(int argc, char** argv) {
#if !defined(MFEM_USE_MPI)
  std::printf("SKIP: test_thin_surface3d_guard needs an MPI build\n");
  return 77;
#else
  mfem::Mpi::Init(argc, argv);
  mfem::Hypre::Init();
  check_expected_ranks();
  try {
    note("test_thin_surface3d_guard on %d rank(s)", nranks());
    stage1();
    stage2();
    rule();
    sequence();
  } catch (const std::exception& e) {
    check(false, "exception: %s", e.what());
  }
  return finish("test_thin_surface3d_guard");
#endif
}
