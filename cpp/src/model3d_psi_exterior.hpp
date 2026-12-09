// Internal to the 3D engine: the exterior term of the pickup flux with a background (model3d_psi_exterior.cpp).
#pragma once

#include <vector>

#include <mfem.hpp>
#include <nlohmann/json.hpp>

#include "axionmultiphysics/background.hpp"
#include "axionmultiphysics/core.hpp"

namespace axmp {

// True when some term of the background that enters the pickup flux has a potential whose normal component does not
// vanish on the sphere |x - c| = R1: a grid_A, or an axisymmetric term whose axis misses c by more than 1e-9 R1.
bool psi_exterior_needed(const BackgroundField& bg, const double c[3], double R1);

struct PsiExterior {
  double E = 0;            // the exterior term per readout ampere (H T m^2), before the orientation step
  nlohmann::json report;   // checks.Psi_exterior, oriented as the reported Psi (value, by_degree, moment)
  std::vector<Error> warnings;  // background.psi_exterior_truncated
};

// The exterior term E = oint_S psi_p (A_bg . n) dS of the reciprocal pickup flux, S the sphere of centre c and radius
// R1 (the inner surface of the mapped shell, element attribute shell_attr), psi_p the exterior scalar potential of the
// pickup field: E = sum_{l >= 1, m} M_lm N_lm / ((l + 1) R1^(2l + 1) n_lm) with the real regular solid harmonics R_lm
// about c, M_lm = oint R_lm B_pick . n over the faces between the shell and the elements inside it (equal to the
// volume moment int grad R_lm . B_pick over those elements: the curl of an edge-element field is divergence-free in
// each element with a continuous normal component), N_lm = R1^(l+2) int Y_lm (A_bg . n) dOmega and n_lm = int Y_lm^2
// dOmega by two product rules on the exact sphere. A_bg is the sum over the terms that enter the pickup flux, times
// bg_scale. The degree is raised from 12 by 4 to at most 24 while the series' tail exceeds 1e-6 of the total.
// `automatic`: the readout's orientation is chosen so that Psi >= 0 (the report is oriented as the reported Psi; E
// itself is returned before that step, which the caller applies to the sum). Collective (every rank).
PsiExterior psi_exterior(mfem::ParMesh& pm, const mfem::ParGridFunction& A_pick, int shell_attr,
                         const BackgroundField& bg, double bg_scale, const double c[3], double R1, double I_pick,
                         double Psi_ball, bool automatic);

}  // namespace axmp
