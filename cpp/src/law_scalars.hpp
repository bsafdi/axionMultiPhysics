// The scene scalars of a region with a nonlinear B-H law: secant and differential relative permeability and M/M_sat
// at the |B| the scene writes. Internal: not installed. Shared by the axisymmetric and the 3D scene writers.
#pragma once

#include <cmath>
#include <limits>

#include "axionmultiphysics/materials.hpp"
#include "bh_laws.hpp"
#include "axionmultiphysics/units.hpp"

namespace axmp {

// The saturation polarization J_sat of a law, T: the law report's (bhlaws::saturation_polarization), so that the scene and
// the report agree.
inline double law_J_saturation_T(const BHLaw& law) { return bhlaws::J_saturation_T(law); }

struct LawScalars {
  double mu_r_secant, mu_r_differential, M_over_Msat;
};

// The scalars at |B| = B (T) of a law whose saturation polarization is J_sat_T. M_over_Msat is 0 when J_sat_T = 0.
inline LawScalars law_scalars(const BHLaw& law, double J_sat_T, double B) {
  const double H = law.H(B);
  LawScalars s;
  s.mu_r_secant = B > 0 ? B / (units::mu0 * H) : 1.0 / (units::mu0 * law.nu0());
  s.mu_r_differential = 1.0 / (units::mu0 * law.dHdB(B));
  s.M_over_Msat = J_sat_T != 0.0 ? (B / units::mu0 - H) / (J_sat_T / units::mu0) : 0.0;
  return s;
}

}  // namespace axmp
