// The exterior term of the 3D pickup flux with a background (model3d_psi_exterior.hpp).
#include "model3d_psi_exterior.hpp"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "axionmultiphysics/units.hpp"
#include "background_terms.hpp"
#include "model_errors.hpp"

namespace axmp {

namespace {

constexpr int kLmax = 24;

double point_line_distance(const double c[3], const double p[3], const double dir[3]) {
  const double dn = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
  const double d[3] = {c[0] - p[0], c[1] - p[1], c[2] - p[2]};
  const double t = (d[0] * dir[0] + d[1] * dir[1] + d[2] * dir[2]) / dn;
  const double q = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - t * t;
  return std::sqrt(std::max(q, 0.0));
}

}  // namespace

bool psi_exterior_needed(const BackgroundField& bg, const double c[3], double R1) {
  for (int k = 0; k < bg.n_terms(); ++k) {
    if (!bg.psi_enabled(k)) continue;
    const BackgroundField::AxisInfo ax = bg.axis(k);
    if (!ax.axisymmetric) return true;
    if (point_line_distance(c, ax.point, ax.dir) > 1e-9 * R1) return true;
  }
  return false;
}

PsiExterior psi_exterior(mfem::ParMesh& pm, const mfem::ParGridFunction& A_pick, int shell_attr,
                         const BackgroundField& bg, double bg_scale, const double c[3], double R1, double I_pick,
                         double Psi_ball, bool automatic) {
  using nlohmann::json;
  const int L1 = kLmax + 1, nlm = L1 * L1;
  bgsrc::SolidHarmonics H(kLmax);
  // N_lm / R1^(l+2) and n_lm on the exact sphere, two product rules (nt Gauss-Legendre nodes in cos theta, 2 nt steps
  // in phi)
  const int nt1 = std::max(48, kLmax + 36), nt2 = nt1 + 16;
  std::vector<double> NC[2], NS[2], nC[2], nS[2];
  for (int r = 0; r < 2; ++r) {
    const int nt = r == 0 ? nt1 : nt2, np = 2 * nt;
    NC[r].assign(nlm, 0.0), NS[r].assign(nlm, 0.0), nC[r].assign(nlm, 0.0), nS[r].assign(nlm, 0.0);
    std::vector<double> ct, wt;
    bgsrc::gauss_legendre(nt, ct, wt);
    for (int i = 0; i < nt; ++i) {
      const double st = std::sqrt(std::max(0.0, 1.0 - ct[i] * ct[i]));
      for (int j = 0; j < np; ++j) {
        const double ph = 2.0 * bgsrc::kPi * (j + 0.5) / np, w = wt[i] * 2.0 * bgsrc::kPi / np;
        const double om[3] = {st * std::cos(ph), st * std::sin(ph), ct[i]};
        const double x[3] = {c[0] + R1 * om[0], c[1] + R1 * om[1], c[2] + R1 * om[2]};
        double A[3];
        bg.eval_psi(x, A);
        const double an = bg_scale * (A[0] * om[0] + A[1] * om[1] + A[2] * om[2]);
        H.eval(om, false);
        for (int k = 0; k < nlm; ++k) {
          NC[r][k] += w * H.C[k] * an;
          NS[r][k] += w * H.S[k] * an;
          nC[r][k] += w * H.C[k] * H.C[k];
          nS[r][k] += w * H.S[k] * H.S[k];
        }
      }
    }
  }
  // M_lm: oint R_lm B_pick . n over the faces between the elements inside the sphere and the shell, from inside
  std::vector<double> M(2 * nlm, 0.0);  // C then S
  long faces[2] = {0, 0};               // interface faces visited, of them shared between ranks (summed over ranks)
  {
    pm.ExchangeFaceNbrData();
    const int order = A_pick.ParFESpace()->GetMaxElementOrder();
    const int qorder = std::min(25, kLmax + 2 * order + 1);
    mfem::Vector B(3), x(3), nor(3);
    auto accumulate = [&](mfem::FaceElementTransformations& FT, bool inner_is_1) {
      const mfem::IntegrationRule& ir = mfem::IntRules.Get(FT.GetGeometryType(), qorder);
      for (int q = 0; q < ir.GetNPoints(); ++q) {
        const mfem::IntegrationPoint& ip = ir.IntPoint(q);
        FT.SetAllIntPoints(&ip);
        mfem::ElementTransformation& Te = inner_is_1 ? *FT.Elem1 : *FT.Elem2;
        A_pick.GetCurl(Te, B);
        mfem::CalcOrtho(FT.Jacobian(), nor);  // outward of Elem1, scaled by the area element
        if (!inner_is_1) nor.Neg();
        FT.Transform(ip, x);
        const double d[3] = {x(0) - c[0], x(1) - c[1], x(2) - c[2]};
        const double bn = ip.weight * (B * nor);
        H.eval(d, false);
        for (int k = 0; k < nlm; ++k) {
          M[k] += H.C[k] * bn;
          M[nlm + k] += H.S[k] * bn;
        }
      }
    };
    for (int f = 0; f < pm.GetNumFaces(); ++f) {
      int e1 = -1, e2 = -1;
      pm.GetFaceElements(f, &e1, &e2);
      if (e1 < 0 || e2 < 0) continue;  // a boundary face or a shared face (below)
      const bool s1 = pm.GetAttribute(e1) == shell_attr, s2 = pm.GetAttribute(e2) == shell_attr;
      if (s1 == s2) continue;
      mfem::FaceElementTransformations* FT = pm.GetFaceElementTransformations(f);
      accumulate(*FT, !s1);
      ++faces[0];
    }
    for (int sf = 0; sf < pm.GetNSharedFaces(); ++sf) {
      const int lf = pm.GetSharedFace(sf);
      int e1 = -1, e2 = -1;
      pm.GetFaceElements(lf, &e1, &e2);
      if (e1 < 0 || e2 >= 0) continue;
      const int nbr = -1 - e2;
      const bool s1 = pm.GetAttribute(e1) == shell_attr, s2 = pm.face_nbr_elements[nbr]->GetAttribute() == shell_attr;
      if (s1 || !s2) continue;  // the face is counted by the rank that holds its inner element
      mfem::FaceElementTransformations* FT = pm.GetSharedFaceTransformations(sf, false);
      accumulate(*FT, true);
      ++faces[0];
      ++faces[1];
    }
    MPI_Allreduce(MPI_IN_PLACE, M.data(), 2 * nlm, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, faces, 2, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  }
  // the series per degree, both rules (per readout ampere)
  std::vector<double> by[2];
  for (int r = 0; r < 2; ++r) {
    by[r].assign(L1, 0.0);
    for (int l = 1; l <= kLmax; ++l) {
      double s = 0;
      for (int m = 0; m <= l; ++m) {
        const int k = H.at(l, m);
        if (nC[r][k] > 0) s += M[k] * NC[r][k] / nC[r][k];
        if (m > 0 && nS[r][k] > 0) s += M[nlm + k] * NS[r][k] / nS[r][k];
      }
      // N_lm carries R1^(l+2) (the integral above is over the unit sphere): R1^(l+2) / R1^(2l+1) = R1^(1-l)
      by[r][l] = s / ((l + 1) * std::pow(R1, l - 1)) / I_pick;
    }
  }
  auto partial = [&](int r, int L) {
    double s = 0;
    for (int l = 1; l <= L; ++l) s += by[r][l];
    return s;
  };
  int L = 12;
  auto tail_at = [&](int LL) {
    const double tot = Psi_ball + partial(1, LL);
    return tot != 0 ? std::fabs(partial(1, LL) - partial(1, LL - 2)) / std::fabs(tot) : 0.0;
  };
  while (tail_at(L) > 1e-6 && L < kLmax) L += 4;
  PsiExterior out;
  out.E = partial(1, L);
  const double total = Psi_ball + out.E;
  const double tail = tail_at(L);
  const double quad = total != 0 ? std::fabs(partial(0, L) - partial(1, L)) / std::fabs(total) : 0.0;
  const double o = automatic && total < 0 ? -1.0 : 1.0;  // the orientation step that follows
  // the pickup problem's total moment per readout ampere: int_ball B_pick = (2/3) mu0 m, from the degree-1 moments
  // (C_1^0 = z, C_1^1 = -x/2, S_1^1 = -y/2)
  const double f = 3.0 / (2.0 * units::mu0 * I_pick);
  const json moment = {-2.0 * o * M[H.at(1, 1)] * f, -2.0 * o * M[nlm + H.at(1, 1)] * f, o * M[H.at(1, 0)] * f};
  json by_degree = json::array();
  for (int l = 1; l <= L; ++l) by_degree.push_back(o * by[1][l]);
  out.report = {{"value_SI_H_T_m2", o * out.E},
                {"fraction", total != 0 ? out.E / total : 0.0},
                {"pickup_moment_A_m2_per_A", moment},
                {"by_degree", by_degree},
                {"L", L},
                {"tail", tail},
                {"quadrature", quad},
                {"domain_center_m", {c[0], c[1], c[2]}},
                {"interface_faces", faces[0]},
                {"interface_faces_shared", faces[1]},
                {"domain_radius_m", R1},
                {"form", "oint_S psi_p A_bg . n by solid harmonics"}};
  if (std::max(tail, quad) > 1e-5) {
    // where the nearest source of the terms in the flux lies decides what helps: outside S the series falls as (a/d)^l
    // whatever R1, inside as (a d / R1^2)^l
    bool outside = false, inside = false;
    for (int k = 0; k < bg.n_terms(); ++k) {
      if (!bg.psi_enabled(k) || (bg.kind(k) != "loop" && bg.kind(k) != "dipole")) continue;
      const double gap = bg.term_source_gap(k, c, R1);
      double sd[3];
      const BackgroundField::AxisInfo ax = bg.axis(k);
      for (int i = 0; i < 3; ++i) sd[i] = ax.point[i] - c[i];
      const bool out_k = std::sqrt(sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2]) > R1 && gap > 0;
      (out_k ? outside : inside) = true;
    }
    std::string hint;
    if (quad > 1e-5 && quad >= tail)
      hint = "A source wire is close to the domain sphere, where the quadrature of A_bg . n is hard: change "
             "mesh.domain_radius.";
    else if (outside)
      hint = "The pickup structure is too close to the background's source: the series falls as (size of the pickup "
             "structure / distance of the source)^l, and the domain radius does not help. Give the nearby source as a "
             "meshed winding, or check the result against such a design.";
    else if (inside)
      hint = "A source lies inside the domain sphere: the series falls as (a d / R1^2)^l; enlarge mesh.domain_radius.";
    else
      hint = "The background's potential varies on the scale of the pickup structure on the domain sphere: enlarge "
             "mesh.domain_radius or check the result on a finer grid.";
    json full = json::array();
    for (int l = 1; l <= L; ++l) full.push_back(o * by[1][l]);
    out.warnings.push_back(Error(
        strcat("the exterior term of the pickup flux has not converged to 1e-5 of Psi by degree ", L, " (tail ", tail,
               ", difference of the two quadrature rules ", quad, " of Psi)"),
        "/background", hint, model::codes::background_psi_exterior_truncated,
        json{{"tail", tail}, {"quadrature", quad}, {"by_degree", full}, {"L", L}}.dump()));
  }
  return out;
}

}  // namespace axmp
