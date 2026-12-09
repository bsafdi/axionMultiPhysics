// External static field: the legacy kinds in the meridional plane (flux function psi(r, z) and B(r, z) of a uniform
// field or an (r, z) grid about the z axis through the origin), and the general kinds in 3D (a uniform field about a
// placed axis, an (r, z) grid about a placed axis, circular loops, point dipoles, a 3D grid of the vector potential,
// and sums of these).
#pragma once

#include <memory>
#include <vector>

#include <nlohmann/json.hpp>

#include "axionmultiphysics/spec.hpp"

namespace axmp {

class BackgroundField {
 public:
  BackgroundField() = default;
  explicit BackgroundField(const spec::Background& b);
  bool active() const { return type_ != 0; }

  // ------------------------------------------------------------------ meridional queries (the axisymmetric engine)
  // Served for a legacy background and for every background that is axisymmetric about the z axis; zero otherwise.
  bool inside(double r, double z) const;
  double psi(double r, double z) const;  // Wb/rad (r A_phi)
  void B(double r, double z, double& Br, double& Bz) const;
  // The gradient of B at (r, z), from the same interpolant as B(): dBr/dr, dBr/dz, dBz/dr, dBz/dz (T/m). Zero where
  // B() is zero or constant: no background, a uniform one, outside a grid. The Hermite scheme gives the second
  // derivatives of its psi (divergence-free: Br/r + dBr/dr + dBz/dz = 0), with their limits on the axis; the bilinear
  // scheme the gradient of its interpolant of Br and Bz. Both are one-sided across the lines of the grid, in the cell
  // that B() uses. The analytic kinds differentiate their closed forms numerically.
  void dB(double r, double z, double& dBr_dr, double& dBr_dz, double& dBz_dr, double& dBz_dz) const;
  // A grid's box in the meridional plane; false (the arguments untouched) for a background without an (r, z) grid
  // about the z axis.
  bool grid_box(double& r_lo, double& r_hi, double& z_lo, double& z_hi) const;
  // The signed distance (m) in the meridional plane from (r, z) to the edge of the grid, where the field is cut:
  // negative inside (minus the distance to the nearest cut side), 0 on it, positive outside (the distance to the
  // box). The side on the axis (r_lo == 0) is not a cut. -infinity for a background without a grid (no edge).
  // edge_distance(r, z) <= 0 exactly where inside(r, z).
  double edge_distance(double r, double z) const;

  // ------------------------------------------------------------------ 3D queries (every kind)
  // A legacy background: uniform or grid about the z axis through the origin, written with today's keys (or a
  // spelling that the parser canonicalizes to them). The engines run today's statements for it.
  bool legacy() const { return type_ == 1 || type_ == 2; }
  // Every term axisymmetric about the global z axis (the axisymmetric engine's admissibility); a legacy one is.
  bool axisymmetric_about_z() const;
  // B (T) and, when A is not null, the potential A (T m) at a point (m). A of every kind but grid_A is the free-space
  // potential of its source (uniform: B x (x - center)/2 about its axis).
  void eval(const double x[3], double B[3], double* A) const;
  // G[3 i + j] = dB_i/dx_j (T/m).
  void gradB(const double x[3], double G[9]) const;
  // The magnetic scalar potential chi (A; H = -grad chi) of the analytic kinds: has_potential() is false when a term
  // is a grid. `branch` selects a loop's cut: 0 the plane of the loop outside it (chi = -sgn(z') I (2 pi - Omega) /
  // (4 pi), continuous through the disc, -+I/2 far away), 1 the disc (chi = sgn(z') I Omega / (4 pi), zero at
  // infinity); other kinds ignore it.
  bool has_potential() const;
  double chi(const double x[3], int branch) const;
  bool has_grid() const;  // an (r, z) grid (placed or not) or a grid_A among the terms
  bool bilinear() const { return type_ == 2 && !hermite_; }
  // The signed distance (m) to the cut of the grid term (its frame for a placed grid, the six faces for grid_A):
  // negative inside, positive outside; -infinity without a grid.
  double edge_distance(const double x[3]) const;
  // |B_t| (T) of the grid term on the nearest cut face, at the projection of x on it, from inside; 0 without a grid.
  double tangential_at_edge(const double x[3]) const;
  // The distance (m) to the nearest wire of a loop or dipole point; +infinity without one.
  double source_distance(const double x[3]) const;
  double term_source_distance(int k, const double x[3]) const;  // the same for term k
  // Per term (Psi is linear in A_bg): a legacy background is one term.
  struct AxisInfo {
    bool axisymmetric = false;
    double point[3] = {0, 0, 0}, dir[3] = {0, 0, 1};
  };
  int n_terms() const;
  AxisInfo axis(int k) const;
  // The term's part of eval (the top-level scale included), so that the terms add up to eval.
  void eval_term(int k, const double x[3], double B[3], double* A) const;
  bool term_axisymmetric_about_z(int k) const;
  bool free_space(int k) const;    // false only for grid_A with gauge "unspecified"
  bool psi_enabled(int k) const;   // the term's "psi" key
  bool center_given(int k) const;  // uniform: "center" written in the document
  // The kind of a term ("uniform", "grid", "loop", "dipole", "grid_A") and its JSON pointer in the document.
  std::string kind(int k) const;
  std::string term_path(int k) const;
  // The grid term's containment of the ball |x - c| <= R (closed form: the box of grid_A, the (r, z) box in the frame
  // of a placed grid); true for a term without a grid. `needed` gets the box that would contain it.
  bool term_contains_ball(int k, const double c[3], double R, nlohmann::json* needed = nullptr) const;
  // The smallest distance of the term's wire (loop) or point (dipole) to the sphere |x - c| = R; +infinity otherwise.
  double term_source_gap(int k, const double c[3], double R) const;
  // The divergence check of a grid_A term on the sphere |x - c| = R: eta = R rms(div A) / rms|A| over the points of
  // the product rule (nt Gauss-Legendre nodes in cos theta, 2 nt equal steps in phi); 0 for other kinds. `h` gets the
  // largest node spacing of the grid.
  double term_div_eta(int k, const double c[3], double R, int nt, double* h = nullptr) const;
  // A summed over the terms with psi enabled.
  void eval_psi(const double x[3], double A[3]) const;
  // The meridional flux function r A_phi of the terms with psi enabled (equal to psi(r, z) when no term is excluded).
  double psi_in_flux(double r, double z) const;
  // Bytes held by the grid_A term (24 per node), 0 otherwise.
  size_t memory_bytes() const;
  // Kinds, frames, memory and flags of a background off the default path (static.background of the results).
  nlohmann::json describe() const;

  struct Term;  // a general term (background.cpp, background_sources.cpp)

 private:
  int type_ = 0;  // 0 none, 1 uniform, 2 grid (legacy), 3 general
  bool hermite_ = true;  // bicubic Hermite psi (C1, consistent B) or the legacy bilinear scheme
  double Bz0_ = 0, scale_ = 1;
  std::vector<double> r_, z_, Br_, Bz_, psi_;
  std::vector<double> u_;              // u = r^2 nodes
  std::vector<double> pr_, pz_, prz_;  // d psi/du = Bz/2, d psi/dz = -r Br, d2 psi/du dz at the nodes
  std::vector<std::shared_ptr<const Term>> terms_;  // type 3
  bool axi_z_ = false;                 // type 3: every term axisymmetric about the z axis
  void locate(double r, double z, int& i, int& j, double& tr, double& tz) const;
  // bicubic Hermite evaluation in (u = r^2, z): psi, d psi/du, d psi/dz
  void hermite(double r, double z, double& p, double& p_u, double& p_z) const;
  // the same patch and cell: d psi/dz and the second derivatives d2 psi/du2, d2 psi/du dz, d2 psi/dz2
  void hermite_second(double r, double z, double& p_z, double& p_uu, double& p_uz, double& p_zz) const;
  // the legacy kinds in 3D (no scale beyond the object's own)
  void eval_legacy(const double x[3], double B[3], double* A) const;
  void gradB_legacy(const double x[3], double G[9]) const;
  int grid_term() const;  // index of the grid term of a type-3 object, -1 without one
};

// The cylindrical gradient of an axisymmetric field in Cartesian components: G[3 i + j] = dB_i/dx_j at a point whose
// distance from the axis is rho along the unit vector rh (any unit vector normal to e3 when rho = 0), the field
// B_rho = br, and its derivatives (dBr/drho, dBr/dz, dBz/drho, dBz/dz) in the frame of the axis e3.
void cylindrical_gradient(const double rh[3], const double e3[3], double rho, double br, double dbr_dr, double dbr_dz,
                          double dbz_dr, double dbz_dz, double G[9]);

}  // namespace axmp
