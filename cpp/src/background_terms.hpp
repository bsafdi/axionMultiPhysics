// Internal to the background field: the terms of a background off the default path (background.cpp) and the
// analytic sources and the 3D potential grid (background_sources.cpp). Not installed.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "axionmultiphysics/background.hpp"

namespace axmp::bgsrc {

constexpr double kPi = 3.14159265358979323846;
// background.source_near_material: the indicator h |grad B| / |B| of the background on a non-air element (a
// superconductor's surface elements only) above which the warning says that the elements may not resolve an analytic
// source's field. An indicator, not a bound: at one value the error scatters by a factor 10 and depends on the order
// and the engine. Set where the measured force error approaches 1 % at order 2 (a sphere near a dipole just outside
// the domain or near a loop's wire, against the multipole series; docs/physics/general_backgrounds.md, "Sources near
// material"): the axisymmetric engine, and superconductors in both engines, stayed below 1 % up to the refusal (2D
// within 8.8e-3 up to 1.8; superconductors in 3D within 1.5e-3 up to 1.76); the 3D engine's volume form on magnetic
// bodies was within 7.2e-3 up to 1.0 and approached 1 % above it (8.5e-3 at 1.18; the air's mesh.size 0.03 m). The
// error of a force layer whose air reaches near a dipole is not seen here: kDipoleObstacleRatio below.
constexpr double kSourceResolutionThreshold2D = 1.5;
constexpr double kSourceResolutionThreshold3D = 1.0;
constexpr double kSourceResolutionThresholdSuperconductor = 1.5;
// The force layer next to a point dipole (outside the domain sphere): an element with a vertex nearer to a dipole than
// this fraction of its own diameter is an obstacle of the layer. The dipole's field changes by orders of magnitude
// across such an element, which the layer's quadrature does not integrate. Measured (3D, order 2, a mu_r 10 sphere
// near a dipole, the largest diameter over distance h/d of the layer's elements varied by the air's size): volume
// form within 0.85 % up to h/d 2.04 with the moment along the line to the body (1.0 % at 1.68 across it), -1.6 % at
// 2.8, -3.1 % to -19.5 % from 10.5 (docs/physics/forces.md, "Limits"). The rule removes that failure only; coarse air
// around a body costs percents of the force whatever the dipole (the same page).
constexpr double kDipoleObstacleRatio = 0.5;
// The hint of background.source_near_material: what refining the material does, and what it does not.
inline constexpr const char* kSourceNearMaterialHint =
    "Refine the material near the source (its mesh_size or surface_size), or move the source. That resolves the "
    "source's field in the material; the force on a body also needs the air between the body and the source resolved "
    "(the force's method and its warning say when it is not).";
// What the force's fallback warning says when that obstacle touches the body.
inline constexpr const char* kDipoleLayerRemedy =
    " The air elements between the body and the dipole are larger than their distance to it, and the dipole's field "
    "changes by orders of magnitude across them: refine the air between the body and the domain sphere (mesh.size, or "
    "a vacuum region with its own mesh_size in the gap) for the volume form, or move the body away from the dipole.";
inline bool touches_dipole(const std::string& touches) {
  return touches.find("the neighbourhood of a background dipole") != std::string::npos;
}

// The field of a filamentary circular loop of radius a carrying I (A), right-handed about its axis, at the meridional
// point (rho >= 0, z) of its own frame: the flux function psi = rho A_phi (Wb/rad), B_rho and B_z (T). The
// arithmetic-geometric mean in a cancellation-free form (complete elliptic integrals K and the combination S).
void loop_meridional(double a, double I, double rho, double z, double& psi, double& Brho, double& Bz);
// The solid angle (sr) of the loop's disc seen from (rho >= 0, z), in [0, 2 pi] for z >= 0 (|z| is used).
double loop_solid_angle(double a, double rho, double z);
// Complete elliptic integrals K(k) and E(k) of k^2 = 1 - kc^2 from the complementary modulus kc (> 0).
void ellip_KE(double kc, double& K, double& E);
// Carlson's symmetric integrals R_F and R_D (duplication algorithm).
double carlson_RF(double x, double y, double z);
double carlson_RD(double x, double y, double z);

// Gauss-Legendre nodes and weights on [-1, 1].
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w);

// The real regular solid harmonics C_l^m and S_l^m (0 <= m <= l <= L) of d = x - c, and their gradients, by the
// recurrence C_0^0 = 1, S_0^0 = 0; C_m^m = -(x C_{m-1}^{m-1} - y S_{m-1}^{m-1}) / (2m), S_m^m = -(y C_{m-1}^{m-1} +
// x S_{m-1}^{m-1}) / (2m); T_l^m = [(2l - 1) z T_{l-1}^m - r^2 T_{l-2}^m] / ((l + m)(l - m)) for T = C, S, l > m
// (r^l P_l^m(cos theta) cos(m phi) / (l + m)! up to sign, and sin): harmonic, homogeneous of degree l, mutually
// orthogonal on spheres about the origin. Their norms are taken by quadrature by the caller, never analytically.
struct SolidHarmonics {
  int L = 0;
  std::vector<double> C, S;    // [l (L + 1) + m]
  std::vector<double> gC, gS;  // [3 (l (L + 1) + m) + j]
  explicit SolidHarmonics(int L_);
  int at(int l, int m) const { return l * (L + 1) + m; }
  void eval(const double d[3], bool grad);
};

// The C1 cubic Hermite interpolant along one axis with the slopes of the five-point Lagrange polynomials (the window
// shifted to stay inside the array; through all nodes when there are fewer than five).
struct Axis1D {
  std::vector<double> x;
  std::vector<int> lo;      // first node of the slope window of node i
  int w = 0;                // window size
  std::vector<double> s;    // slope weights: s[i * w + k] multiplies the value at node lo[i] + k
  void build(const std::vector<double>& nodes);
  bool inside(double q) const { return q >= x.front() && q <= x.back(); }
  // The weights of the value, first and second derivatives at q (inside) over the nodes first .. first + n - 1
  // (n <= 6).
  void weights(double q, int& first, int& n, double W[6], double D[6], double DD[6]) const;
};

// A on a box (grid_A): the tensor product of three Axis1D, zero outside the box.
struct GridA {
  Axis1D ax[3];
  std::shared_ptr<const std::vector<double>> A[3];  // index (iz ny + iy) nx + ix
  double h_max = 0;                                  // largest node spacing
  // A (T m), its Jacobian J[3 c + j] = dA_c/dx_j and, when H is not null, the second derivatives
  // H[9 c + 3 j + l] = d2 A_c/dx_j dx_l. False (and zeros) outside the box.
  bool eval(const double x[3], double Aout[3], double J[9], double* H) const;
  bool inside(const double x[3]) const {
    return ax[0].inside(x[0]) && ax[1].inside(x[1]) && ax[2].inside(x[2]);
  }
};

}  // namespace axmp::bgsrc

namespace axmp {

struct BackgroundField::Term {
  enum Kind { Uniform, Grid, Loop, Dipole, GridA } kind = Uniform;
  std::string path;          // JSON pointer of the term
  double s = 1.0;            // scale: the term's times the sum's
  bool psi = true, center_given = false, free_space = true;
  double c[3] = {0, 0, 0};   // a point on the axis (uniform, grid, loop), the dipole's position
  double e3[3] = {0, 0, 1};  // the unit axis (uniform: along B; grid, loop: the given axis)
  double B0[3] = {0, 0, 0};  // uniform: the field (scaled)
  std::shared_ptr<const BackgroundField> grid;  // grid: the legacy (r, z) grid (scaled), evaluated in the frame
  double a = 0, I = 0;       // loop: radius and current (scaled)
  double m[3] = {0, 0, 0};   // dipole: moment (scaled)
  std::shared_ptr<const bgsrc::GridA> ga;  // grid_A (values unscaled; `s` applied on evaluation)

  // the frame of an axisymmetric term at x: d = x - c, z' = d . e3, rho_vec = d - z' e3
  void frame(const double x[3], double& zp, double rv[3], double& rho) const;
  void eval(const double x[3], double B[3], double* A) const;
  void gradB(const double x[3], double G[9]) const;
  double chi(const double x[3], int branch) const;
  bool axisymmetric_about_z() const;
  double source_distance(const double x[3]) const;
};

// The conditions under which the pickup flux is offered with a background off the default path, or with a legacy one
// whose axis misses the centre c of the domain sphere of radius R1 (docs/physics/general_backgrounds.md): throws
// background.psi_not_established (details.reason, the term and what would establish it); appends the warning
// background.div_check to `warnings`. R1 <= 0: the sphere is not known yet, and the checks that need it are left to
// the solve. Terms with "psi": false are exempt.
void check_psi_offered(const spec::Background& b, const BackgroundField& bg, const double c[3], double R1,
                       std::vector<Error>& warnings);

// Every point dipole of the background outside the meshed domain, the ball |x - c| <= R (the 3D domain sphere, or the
// axisymmetric engine's half disc about (0, z0) seen as a ball): background.dipole_in_domain otherwise.
void check_dipoles_outside(const BackgroundField& bg, const double c[3], double R);

}  // namespace axmp
