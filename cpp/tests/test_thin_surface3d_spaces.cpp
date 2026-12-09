// Finite-element spaces on the cracked 3D mesh, on 1, 2 and 4 MPI ranks (ctest runs it on each):
//  (a) numbering: the cracked and the uncracked ParMesh built from one partition agree element by element: ND values
//      copied with each element's DOF transformations (T1 T0^-1) and H1 values copied raw are exact at every
//      reference point, ND orders 1 to 3 and H1 orders 1 to 4;
//  (b) traces: the pair traces n x A and n . curl A on both sides against the field evaluated in each volume element
//      (MFEM's own GetVectorValue and GetCurl), random fields, orders 1 to 3, straight and curved meshes;
//  (d') the linear pair form on a closed shell against its value computed on the cube's faces with a tensor Gauss rule,
//      for fields piecewise polynomial on the two sides (exactly represented); the same number on every rank count;
//  (c) the tied gradient: G_tied = G_cracked E, E x = the raw H1 copy, G_cracked E x = E_ND G_0 x on random
//      potentials (orders 2 and 3), and the load of a current crossing a sheet is orthogonal to G_tied but not to
//      G_cracked;
//  (e) the jump space of the preconditioner: its unknowns over all ranks are exactly the serial mesh's H1 DOFs on "+"
//      faces and on no "-" face (orders 1 to 3), whatever rank owns a DOF of a pair's face.
// Tolerances: the identities are exact up to round-off. Bounds are about ten times the largest difference measured
// on a correct implementation (1, 2 and 4 ranks): copies and traces 5e-13 (measured 0 and 4.7e-14 on the curved
// mesh), the pair form 1e-12 (1.0e-13), the crossing load 1e-14 of the cracked component (1.1e-15).
#include "axionmultiphysics/core.hpp"
#include "thin_surface3d_test_util.hpp"

using namespace ts3t;

#if defined(MFEM_USE_MPI)
namespace s3 = axmp::surface3d;

namespace {

const double kIdentity = 5e-13;
const double kPairForm = 1e-12;
const double kCrossing = 1e-14;

BoxSpec junction_spec(int jitter_seed, double jitter, int curved = 0) {
  const int n = 8;
  BoxSpec s;
  s.n = n;
  s.seed = jitter_seed;
  s.jitter = jitter;
  s.curved_order = curved;
  Rect bb;  // y = 4, z in [2, 6], x in [4, 6]: a junction with the plate x = 4
  bb.axis = 1;
  bb.c = 4;
  bb.lo[0] = 2;
  bb.hi[0] = 6;
  bb.lo[1] = 4;
  bb.hi[1] = 6;
  bb.drop_corner[1] = true;
  s.groups = {{10, {plate_x(n, 4, 2, 6)}}, {11, {bb}}, {12, box_shell(1, 7)}};
  return s;
}

void check_loc2ser(Setup& S, const char* name) {
  double worst = 0;
  const mfem::IntegrationRule& rv = *mfem::Geometries.GetVertices(mfem::Geometry::TETRAHEDRON);
  check(S.pm0->GetNE() == S.pm1->GetNE() && S.pm0->GetNE() == static_cast<int>(S.loc2ser.size()),
        "%s: local element counts differ (uncracked %d, cracked %d, partition %zu)", name, S.pm0->GetNE(),
        S.pm1->GetNE(), S.loc2ser.size());
  for (int e = 0; e < std::min(S.pm0->GetNE(), S.pm1->GetNE()); ++e) {
    mfem::ElementTransformation* T0 = S.pm0->GetElementTransformation(e);
    mfem::Vector x0(3), x1(3), xs(3);
    for (int k = 0; k < rv.GetNPoints(); ++k) {
      T0->Transform(rv.IntPoint(k), x0);
      S.pm1->GetElementTransformation(e)->Transform(rv.IntPoint(k), x1);
      S.box.mesh->GetElementTransformation(S.loc2ser[e])->Transform(rv.IntPoint(k), xs);
      x1 -= x0;
      xs -= x0;
      worst = std::max({worst, x1.Normlinf(), xs.Normlinf()});
    }
  }
  worst = gmax(worst);
  check_all(worst <= 1e-12, "%s: the element maps of the two ParMeshes and the serial mesh differ by %.3e", name, worst);
  const long npairs = gsuml(static_cast<long>(S.pairs.size()));
  check_all(npairs == static_cast<long>(S.crack.pairs.size()), "%s: %ld local pairs over the ranks for %zu pairs",
            name, npairs, S.crack.pairs.size());
}

// Values of two fields at the points of a tetrahedral rule in every local element, relative to the largest value.
double compare_elementwise(const mfem::ParGridFunction& u0, mfem::ParMesh& m0, const mfem::ParGridFunction& u1,
                           mfem::ParMesh& m1, bool vector_valued) {
  const mfem::IntegrationRule& ir = mfem::IntRules.Get(mfem::Geometry::TETRAHEDRON, 4);
  double diff = 0, big = 0;
  mfem::Vector a(3), b(3);
  for (int e = 0; e < m0.GetNE(); ++e) {
    mfem::ElementTransformation* T0 = m0.GetElementTransformation(e);
    mfem::ElementTransformation* T1 = m1.GetElementTransformation(e);
    for (int q = 0; q < ir.GetNPoints(); ++q) {
      const mfem::IntegrationPoint& ip = ir.IntPoint(q);
      T0->SetIntPoint(&ip);
      T1->SetIntPoint(&ip);
      if (vector_valued) {
        u0.GetVectorValue(*T0, ip, a);
        u1.GetVectorValue(*T1, ip, b);
        big = std::max(big, a.Normlinf());
        a -= b;
        diff = std::max(diff, a.Normlinf());
      } else {
        const double va = u0.GetValue(*T0, ip), vb = u1.GetValue(*T1, ip);
        big = std::max(big, std::fabs(va));
        diff = std::max(diff, std::fabs(va - vb));
      }
    }
  }
  diff = gmax(diff);
  big = gmax(big);
  return big > 0 ? diff / big : diff;
}

void numbering(Setup& S, const char* name) {
  check_loc2ser(S, name);
  for (int p = 1; p <= 3; ++p) {  // ND: the transformed element-wise copy is exact
    mfem::ND_FECollection fc(p, 3);
    mfem::ParFiniteElementSpace f0(S.pm0.get(), &fc), f1(S.pm1.get(), &fc);
    mfem::Vector x0(f0.GetTrueVSize()), x1(f1.GetTrueVSize());
    x0.Randomize(100 + 7 * p + rank());
    mfem::ParGridFunction u0(&f0), u1(&f1);
    u0.SetFromTrueDofs(x0);
    u1 = 0.0;
    transformed_copy(f0, u0, f1, u1);
    u1.ParallelProject(x1);  // the owner's copy
    u1.SetFromTrueDofs(x1);
    const double err = compare_elementwise(u0, *S.pm0, u1, *S.pm1, true);
    check_all(err <= kIdentity, "%s: ND order %d, the transformed element-wise copy differs by %.3e (relative)", name,
              p, err);
    note("  %s: ND%d transformed copy %.2e", name, p, err);
  }
  for (int p = 1; p <= 4; ++p) {  // H1: the raw element-wise copy is exact (orientations preserved by the crack)
    mfem::H1_FECollection fc(p, 3);
    mfem::ParFiniteElementSpace f0(S.pm0.get(), &fc), f1(S.pm1.get(), &fc);
    mfem::Vector x0(f0.GetTrueVSize()), x1(f1.GetTrueVSize());
    x0.Randomize(200 + 7 * p + rank());
    mfem::ParGridFunction u0(&f0), u1(&f1);
    u0.SetFromTrueDofs(x0);
    u1 = 0.0;
    transformed_copy(f0, u0, f1, u1, false);
    u1.ParallelProject(x1);
    u1.SetFromTrueDofs(x1);
    const double err = compare_elementwise(u0, *S.pm0, u1, *S.pm1, false);
    check_all(err <= kIdentity, "%s: H1 order %d, the raw element-wise copy differs by %.3e (relative)", name, p, err);
    note("  %s: H1%d raw copy %.2e", name, p, err);
  }
}

void traces(Setup& S, const char* name) {
  mfem::ParMesh& pm = *S.pm1;
  double L = 1.0;
  for (int p = 1; p <= 3; ++p) {
    mfem::ND_FECollection fc(p, 3);
    mfem::ParFiniteElementSpace fes(&pm, &fc);
    mfem::Vector x(fes.GetTrueVSize());
    x.Randomize(300 + 11 * p + rank());
    mfem::ParGridFunction u(&fes);
    u.SetFromTrueDofs(x);
    double eA = 0, eB = 0, bigA = 0, bigB = 0, ex = 0, en = 0, ew = 0;
    long bad_vdofs = 0, bad_side = 0, npts = 0, bad_pair = 0;
    s3::for_each_pair_trace(fes, S.pairs, 2 * p + 1, [&](const s3::PairTrace& t) {
      if (t.pair < 0 || t.pair >= static_cast<int>(S.pairs.size())) {
        ++bad_pair;
        return;
      }
      const s3::LocalPair& lp = S.pairs[t.pair];
      const int bdr[2] = {lp.bdr_plus, lp.bdr_minus}, el[2] = {lp.elem_plus, lp.elem_minus};
      for (int s = 0; s < 2; ++s) {
        mfem::Array<int> vd;
        fes.GetBdrElementVDofs(bdr[s], vd);
        if (vd.Size() != t.vdofs[s].Size()) {
          ++bad_vdofs;
          continue;
        }
        for (int i = 0; i < vd.Size(); ++i)
          if (vd[i] != t.vdofs[s][i]) ++bad_vdofs;
      }
      double area = 0, wsum = 0;
      {
        mfem::IsoparametricTransformation Tb;
        pm.GetBdrElementTransformation(lp.bdr_plus, &Tb);
        const mfem::IntegrationRule& ir = mfem::IntRules.Get(mfem::Geometry::TRIANGLE, 2 * p + 1);
        for (int q = 0; q < ir.GetNPoints(); ++q) {
          Tb.SetIntPoint(&ir.IntPoint(q));
          area += ir.IntPoint(q).weight * Tb.Weight();
        }
      }
      mfem::Array<int> bv, ev;
      mfem::Vector loc, A(3), C(3), xx(3);
      for (const s3::PairTrace::Point& pt : t.points) {
        ++npts;
        wsum += pt.weight;
        const double nn = std::sqrt(dot3(pt.n, pt.n));
        en = std::max(en, std::fabs(nn - 1));
        // the "+" element lies on the side n points to
        {
          mfem::Vector c(3);
          c = 0.0;
          pm.GetElementVertices(lp.elem_plus, ev);
          for (int i = 0; i < ev.Size(); ++i)
            for (int k = 0; k < 3; ++k) c(k) += pm.GetVertex(ev[i])[k] / ev.Size();
          const double d[3] = {c(0) - pt.x[0], c(1) - pt.x[1], c(2) - pt.x[2]};
          if (dot3(d, pt.n) <= 0) ++bad_side;
        }
        for (int s = 0; s < 2; ++s) {
          // the point on the boundary element and in the volume element
          mfem::IsoparametricTransformation Tb;
          pm.GetBdrElementTransformation(bdr[s], &Tb);
          Tb.SetIntPoint(&pt.ip[s]);
          Tb.Transform(pt.ip[s], xx);
          for (int k = 0; k < 3; ++k) ex = std::max(ex, std::fabs(xx(k) - pt.x[k]) / L);
          // n is normal to the face (the columns of the face Jacobian are tangent)
          const mfem::DenseMatrix& J = Tb.Jacobian();
          for (int c = 0; c < 2; ++c) {
            const double tv[3] = {J(0, c), J(1, c), J(2, c)};
            en = std::max(en, std::fabs(dot3(tv, pt.n)) / std::sqrt(dot3(tv, tv)));
          }
          pm.GetBdrElementVertices(bdr[s], bv);
          pm.GetElementVertices(el[s], ev);
          const mfem::IntegrationPoint vip = tri_to_tet(pt.ip[s], bv, ev);
          mfem::ElementTransformation* T = pm.GetElementTransformation(el[s]);
          T->SetIntPoint(&vip);
          T->Transform(vip, xx);
          for (int k = 0; k < 3; ++k) ex = std::max(ex, std::fabs(xx(k) - pt.x[k]) / L);
          u.GetVectorValue(*T, vip, A);
          u.GetCurl(*T, C);
          const double an = dot3(A.GetData(), pt.n);
          double At[3];
          for (int k = 0; k < 3; ++k) At[k] = A(k) - an * pt.n[k];
          const double bn_ref = dot3(C.GetData(), pt.n);
          // the integrator's values
          u.GetSubVector(t.vdofs[s], loc);
          if (pt.trace[s].Height() != loc.Size() || pt.trace[s].Width() != 3 || pt.bn[s].Size() != loc.Size()) {
            ++bad_vdofs;
            continue;
          }
          double tr[3] = {0, 0, 0}, bn = 0;
          for (int i = 0; i < loc.Size(); ++i) {
            for (int k = 0; k < 3; ++k) tr[k] += loc(i) * pt.trace[s](i, k);
            bn += loc(i) * pt.bn[s](i);
          }
          for (int k = 0; k < 3; ++k) eA = std::max(eA, std::fabs(tr[k] - At[k]));
          eB = std::max(eB, std::fabs(bn - bn_ref));
          bigA = std::max(bigA, A.Normlinf());
          bigB = std::max(bigB, C.Normlinf());
        }
      }
      ew = std::max(ew, std::fabs(wsum - area) / area);
    });
    const double rA = gmax(eA) / std::max(gmax(bigA), 1e-300), rB = gmax(eB) / std::max(gmax(bigB), 1e-300);
    const long np = gsuml(npts);
    check_all(gsuml(bad_pair) == 0, "%s: ND%d trace callbacks with a pair index outside the local list", name, p);
    check_all(np > 0, "%s: ND%d no pair points", name, p);
    check_all(gsuml(bad_vdofs) == 0, "%s: ND%d %ld traces whose vdofs or shapes are not the boundary element's", name,
              p, gsuml(bad_vdofs));
    check_all(gsuml(bad_side) == 0, "%s: ND%d %ld points whose n does not point into the \"+\" element", name, p,
              gsuml(bad_side));
    check_all(gmax(ex) <= 1e-12, "%s: ND%d the points of a pair are %.3e apart", name, p, gmax(ex));
    check_all(gmax(en) <= 1e-12, "%s: ND%d n is not a unit normal (%.3e)", name, p, gmax(en));
    check_all(gmax(ew) <= 1e-12, "%s: ND%d the weights do not sum to the face area (%.3e)", name, p, gmax(ew));
    check_all(rA <= kIdentity, "%s: ND%d tangential trace differs from the volume field by %.3e (relative)", name, p,
              rA);
    check_all(rB <= kIdentity, "%s: ND%d n . curl differs from the volume field by %.3e (relative)", name, p, rB);
    note("  %s: ND%d traces at %ld points: tangential %.2e, normal curl %.2e", name, p, np, rA, rB);
  }
}

// The pair form on the closed shell [1/4, 3/4]^3 ("+" outside) for A = A_in inside and A_out outside, polynomials of
// degree p - 1 (exact in ND order p): x^T A x against the integral over the six faces by a 3 x 3 Gauss rule per face.
struct Poly {
  double c[3], M[3][3], Q[3][3];  // A_i = c_i + M_ij x_j + Q_ij x_j^2 (Q only for p = 3)
  void eval(const double* x, double* A, double* curl) const {
    for (int i = 0; i < 3; ++i) {
      A[i] = c[i];
      for (int j = 0; j < 3; ++j) A[i] += M[i][j] * x[j] + Q[i][j] * x[j] * x[j];
    }
    // dA_i/dx_j = M_ij + 2 Q_ij x_j
    auto d = [&](int i, int j) { return M[i][j] + 2 * Q[i][j] * x[j]; };
    curl[0] = d(2, 1) - d(1, 2);
    curl[1] = d(0, 2) - d(2, 0);
    curl[2] = d(1, 0) - d(0, 1);
  }
};
Poly random_poly(std::mt19937& g, bool quadratic) {
  std::uniform_real_distribution<double> U(-1, 1);
  Poly P;
  for (int i = 0; i < 3; ++i) {
    P.c[i] = U(g);
    for (int j = 0; j < 3; ++j) {
      P.M[i][j] = U(g);
      P.Q[i][j] = quadratic ? U(g) : 0.0;
    }
  }
  return P;
}

void pair_form(const char* name) {
  BoxSpec s;
  s.n = 8;
  s.seed = 71;
  s.groups = {{12, box_shell(2, 6)}};
  auto S = make_setup(s, 1);
  const double lo = 0.25, hi = 0.75;
  const double jump = 1.3, cplus = 0.7, cminus = -0.4;
  for (int p = 2; p <= 3; ++p) {
    std::mt19937 g(1000 + p);
    const Poly Pin = random_poly(g, p == 3), Pout = random_poly(g, p == 3);
    // reference: the six faces, n outward ("+" outside), 3-point Gauss-Legendre per direction
    const double gx[3] = {-std::sqrt(0.6), 0.0, std::sqrt(0.6)}, gw[3] = {5.0 / 9, 8.0 / 9, 5.0 / 9};
    double ref = 0;
    for (int ax = 0; ax < 3; ++ax)
      for (int side = 0; side < 2; ++side) {
        const int t1 = (ax + 1) % 3, t2 = (ax + 2) % 3;
        double n[3] = {0, 0, 0};
        n[ax] = side ? 1.0 : -1.0;
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) {
            double x[3];
            x[ax] = side ? hi : lo;
            x[t1] = 0.5 * (lo + hi) + 0.5 * (hi - lo) * gx[a];
            x[t2] = 0.5 * (lo + hi) + 0.5 * (hi - lo) * gx[b];
            const double w = gw[a] * gw[b] * 0.25 * (hi - lo) * (hi - lo);
            double Ai[3], Ci[3], Ao[3], Co[3];
            Pin.eval(x, Ai, Ci);
            Pout.eval(x, Ao, Co);
            double jmp[3];
            for (int k = 0; k < 3; ++k) jmp[k] = Ao[k] - Ai[k];
            const double jn = dot3(jmp, n);
            double jt2 = 0;
            for (int k = 0; k < 3; ++k) jt2 += (jmp[k] - jn * n[k]) * (jmp[k] - jn * n[k]);
            const double bp = dot3(Co, n), bm = dot3(Ci, n);
            ref += w * (jump * jt2 + cplus * bp * bp + cminus * bm * bm);
          }
      }
    // the engine's form
    mfem::ND_FECollection fc(p, 3);
    mfem::ParFiniteElementSpace fes(S->pm1.get(), &fc);
    std::vector<char> inside(S->pm1->GetNE());
    for (int e = 0; e < S->pm1->GetNE(); ++e) {
      mfem::Array<int> ev;
      S->pm1->GetElementVertices(e, ev);
      double c[3] = {0, 0, 0};
      for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 3; ++k) c[k] += S->pm1->GetVertex(ev[i])[k] / 4;
      inside[e] = c[0] > lo && c[0] < hi && c[1] > lo && c[1] < hi && c[2] > lo && c[2] < hi;
    }
    struct Piecewise : public mfem::VectorCoefficient {
      const Poly *in, *out;
      const std::vector<char>* inside;
      Piecewise() : mfem::VectorCoefficient(3) {}
      void Eval(mfem::Vector& V, mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override {
        mfem::Vector x(3);
        T.Transform(ip, x);
        double A[3], C[3];
        ((*inside)[T.ElementNo] ? in : out)->eval(x.GetData(), A, C);
        V.SetSize(3);
        for (int k = 0; k < 3; ++k) V(k) = A[k];
      }
    } coef;
    coef.in = &Pin;
    coef.out = &Pout;
    coef.inside = &inside;
    mfem::ParGridFunction u(&fes);
    u.ProjectCoefficient(coef);
    mfem::Vector X(fes.GetTrueVSize()), AX(fes.GetTrueVSize());
    u.ParallelProject(X);
    mfem::ParBilinearForm a(&fes);
    a.Assemble();
    s3::PairCoefficients c;
    c.jump = {jump};
    c.normal_plus = {cplus};
    c.normal_minus = {cminus};
    s3::add_pair_form(fes, S->pairs, c, a.SpMat());
    a.Finalize();
    std::unique_ptr<mfem::HypreParMatrix> A(a.ParallelAssemble());
    A->Mult(X, AX);
    const double val = gsum(X * AX);
    const double rel = std::fabs(val - ref) / std::fabs(ref);
    check_all(rel <= kPairForm, "%s: order %d, x^T A x = %.15g, the faces' integral %.15g (relative %.3e)", name, p,
              val, ref, rel);
    // symmetric
    mfem::Vector Y(fes.GetTrueVSize()), AY(fes.GetTrueVSize());
    Y.Randomize(77 + rank());
    A->Mult(Y, AY);
    const double sym = std::fabs(gsum(X * AY) - gsum(Y * AX)) / (std::sqrt(gsum(X * X) * gsum(Y * Y)) * A->FNorm());
    check_all(sym <= kPairForm, "%s: order %d, the pair matrix is not symmetric (%.3e)", name, p, sym);
    note("  %s: order %d pair form %.15g against %.15g (relative %.2e)", name, p, val, ref, rel);
  }
}

// (e) The jump space against the serial count on the cracked serial mesh: an H1 DOF is in it when it lies on a "+" face
// of a pair and on no "-" face. Exact. On several ranks a DOF of a pair's face may be owned by a rank that does not hold
// the pair, so the ranks' markers must be combined before the owner selects it.
void jump_space(Setup& S, const char* name) {
  for (int p = 1; p <= 3; ++p) {
    mfem::H1_FECollection hc(p, 3);
    mfem::ParFiniteElementSpace h1(S.pm1.get(), &hc);
    const std::vector<int> sel = s3::jump_space_dofs(h1, S.pairs);
    long bad = 0;
    for (size_t k = 0; k < sel.size(); ++k)
      if (sel[k] < 0 || sel[k] >= h1.GetTrueVSize() || (k > 0 && sel[k] <= sel[k - 1])) ++bad;
    check(bad == 0, "%s: H1 order %d: %ld jump-space entries out of range or repeated", name, p, bad);
    mfem::FiniteElementSpace serial(S.crack.mesh.get(), &hc);
    std::vector<char> on_plus(serial.GetVSize(), 0), on_minus(serial.GetVSize(), 0);
    mfem::Array<int> dofs;
    for (const s3::Pair& q : S.crack.pairs) {
      serial.GetBdrElementDofs(q.bdr_plus, dofs);
      for (int d : dofs) on_plus[d] = 1;
      serial.GetBdrElementDofs(q.bdr_minus, dofs);
      for (int d : dofs) on_minus[d] = 1;
    }
    long expected = 0;
    for (int d = 0; d < serial.GetVSize(); ++d)
      if (on_plus[d] && !on_minus[d]) ++expected;
    const long got = gsuml(static_cast<long>(sel.size()));
    check_all(got == expected && expected > 0, "%s: H1 order %d: jump space of %ld DOFs over the ranks, serial count %ld",
              name, p, got, expected);
    note("  %s: H1 order %d: jump space %ld DOFs (serial %ld)", name, p, got, expected);
  }
}

void tied(Setup& S, const char* name) {
  for (int p = 2; p <= 3; ++p) {
    mfem::H1_FECollection hc(p, 3);
    mfem::ND_FECollection nc(p, 3);
    mfem::ParFiniteElementSpace h0(S.pm0.get(), &hc), h1(S.pm1.get(), &hc), n0(S.pm0.get(), &nc),
        n1(S.pm1.get(), &nc);
    std::unique_ptr<mfem::HypreParMatrix> E = s3::h1_injection(h0, h1);
    std::unique_ptr<mfem::HypreParMatrix> Gt = s3::tied_gradient(h0, h1, n1);
    auto grad = [](mfem::ParFiniteElementSpace& h, mfem::ParFiniteElementSpace& n) {
      mfem::ParDiscreteLinearOperator g(&h, &n);
      g.AddDomainInterpolator(new mfem::GradientInterpolator);
      g.Assemble();
      g.Finalize();
      return std::unique_ptr<mfem::HypreParMatrix>(g.ParallelAssemble());
    };
    auto G0 = grad(h0, n0), Gc = grad(h1, n1);
    check_all(E && Gt, "%s: order %d, no injection or tied gradient", name, p);
    if (!E || !Gt) continue;
    check_all(E->GetGlobalNumRows() == h1.GlobalTrueVSize() && E->GetGlobalNumCols() == h0.GlobalTrueVSize() &&
                  Gt->GetGlobalNumRows() == n1.GlobalTrueVSize() && Gt->GetGlobalNumCols() == h0.GlobalTrueVSize(),
              "%s: order %d, the injection or the tied gradient has the wrong shape", name, p);
    mfem::Vector x(h0.GetTrueVSize());
    x.Randomize(400 + p + rank());
    // E x against the raw H1 copy
    mfem::Vector ex(h1.GetTrueVSize()), ref1(h1.GetTrueVSize());
    E->Mult(x, ex);
    mfem::ParGridFunction a0(&h0), a1(&h1);
    a0.SetFromTrueDofs(x);
    a1 = 0.0;
    transformed_copy(h0, a0, h1, a1, false);
    a1.ParallelProject(ref1);
    ref1 -= ex;
    const double e1 = gmax(ref1.Normlinf()) / gmax(x.Normlinf());
    check_all(e1 <= kIdentity, "%s: order %d, E x differs from the raw H1 copy by %.3e", name, p, e1);
    // G_tied = G_cracked E
    mfem::Vector y1(n1.GetTrueVSize()), y2(n1.GetTrueVSize()), y3(n1.GetTrueVSize());
    Gt->Mult(x, y1);
    Gc->Mult(ex, y2);
    // E_ND G_0 x: the gradient on the uncracked space, carried element by element with the transformations
    mfem::Vector g0(n0.GetTrueVSize());
    G0->Mult(x, g0);
    mfem::ParGridFunction b0(&n0), b1(&n1);
    b0.SetFromTrueDofs(g0);
    b1 = 0.0;
    transformed_copy(n0, b0, n1, b1);
    b1.ParallelProject(y3);
    const double scale = gmax(y3.Normlinf());
    mfem::Vector d12(y1), d13(y1);
    d12 -= y2;
    d13 -= y3;
    const double e12 = gmax(d12.Normlinf()) / scale, e13 = gmax(d13.Normlinf()) / scale;
    check_all(e12 <= kIdentity, "%s: order %d, G_tied x differs from G_cracked E x by %.3e", name, p, e12);
    check_all(e13 <= kIdentity, "%s: order %d, G_tied x differs from E_ND G_0 x by %.3e", name, p, e13);
    note("  %s: order %d: E against the raw copy %.2e, G_tied against G_c E %.2e, against E_ND G_0 %.2e", name, p, e1,
         e12, e13);
  }
}

// A uniform current density crossing the plate: its load is orthogonal to the gradients of potentials single-valued
// across the plate (int J . grad psi = 0 for psi vanishing on the outer boundary) and not to the cracked gradients
// (int_Gamma (J . n) [psi] != 0): the load the cleaning must keep.
void crossing_load(const char* name) {
  BoxSpec s;
  s.n = 8;
  s.seed = 81;
  s.jitter = 0.2;
  s.groups = {{10, {plate_x(8, 4, 2, 6)}}};
  auto S = make_setup(s, 1);
  const int p = 2;
  mfem::H1_FECollection hc(p, 3);
  mfem::ND_FECollection nc(p, 3);
  mfem::ParFiniteElementSpace h0(S->pm0.get(), &hc), h1(S->pm1.get(), &hc), n1(S->pm1.get(), &nc);
  std::unique_ptr<mfem::HypreParMatrix> Gt = s3::tied_gradient(h0, h1, n1);
  mfem::ParDiscreteLinearOperator g(&h1, &n1);
  g.AddDomainInterpolator(new mfem::GradientInterpolator);
  g.Assemble();
  g.Finalize();
  std::unique_ptr<mfem::HypreParMatrix> Gc(g.ParallelAssemble());
  mfem::Vector J(3);
  J = 0.0;
  J(0) = 1.0;
  mfem::VectorConstantCoefficient Jc(J);
  mfem::ParLinearForm b(&n1);
  b.AddDomainIntegrator(new mfem::VectorFEDomainLFIntegrator(Jc));
  b.Assemble();
  std::unique_ptr<mfem::HypreParVector> B(b.ParallelAssemble());
  mfem::Vector ct(Gt->Width()), cc(Gc->Width());
  Gt->MultTranspose(*B, ct);
  Gc->MultTranspose(*B, cc);
  auto outer = [](mfem::ParFiniteElementSpace& h, mfem::Array<int>& ess) {
    mfem::Array<int> m(h.GetParMesh()->bdr_attributes.Max());
    m = 0;
    m[901 - 1] = 1;
    h.GetEssentialTrueDofs(m, ess);
  };
  mfem::Array<int> e0, e1;
  outer(h0, e0);
  outer(h1, e1);
  for (int i : e0) ct(i) = 0.0;
  for (int i : e1) cc(i) = 0.0;
  const double nt = gmax(ct.Normlinf()), nc2 = gmax(cc.Normlinf());
  check_all(nc2 > 1e-6, "%s: the crossing load has no component on the cracked gradients (%.3e): the test is void",
            name, nc2);
  check_all(nt <= kCrossing * nc2, "%s: G_tied^T b = %.3e against G_cracked^T b = %.3e: the tied gradient removes part "
            "of a physical load", name, nt, nc2);
  note("  %s: |G_tied^T b| = %.2e, |G_cracked^T b| = %.2e", name, nt, nc2);
}

}  // namespace
#endif

int main(int argc, char** argv) {
#if !defined(MFEM_USE_MPI)
  std::printf("SKIP: test_thin_surface3d_spaces needs an MPI build\n");
  return 77;
#else
  mfem::Mpi::Init(argc, argv);
  mfem::Hypre::Init();
  check_expected_ranks();
  try {
    note("test_thin_surface3d_spaces on %d rank(s)", nranks());
    {
      auto S = make_setup(junction_spec(91, 0.2), 3);
      numbering(*S, "junction and shell");
      traces(*S, "junction and shell");
      tied(*S, "junction and shell");
      jump_space(*S, "junction and shell");
    }
    {
      auto S = make_setup(junction_spec(92, 0.2, 2), 3);
      numbering(*S, "curved");
      traces(*S, "curved");
    }
    pair_form("closed shell");
    crossing_load("crossing current");
  } catch (const std::exception& e) {
    check(false, "exception: %s", e.what());
  }
  return finish("test_thin_surface3d_spaces");
#endif
}
