#pragma once
// The cutoff function of the volume ("eggshell") form of the Maxwell-stress force on a body that vacuum surrounds
// (docs/physics/forces.md).
//
// The force on everything a closed surface encloses is the flux of the Maxwell stress tensor T through it. For any
// Lipschitz function g that is 1 on the body and 0 on every other source of stress (currents, magnetic material,
// other bodies, the domain's outer boundary), and since div T = 0 wherever the field is a vacuum field,
//   F = -int T . grad g dV,   T = (B B^T - |B|^2/2 I)/mu0,
// over the support of grad g. The identity holds for the exact field whatever g is; only the field's error enters
// the discrete force, through a functional that is smooth when g is smooth. That functional converges at twice the
// rate of the field (the energy rate) instead of the rate of the field's trace on the surface, and the field at the
// body's own surface, singular at its edges, is never sampled.
//
// g is built from two distances: d_b to the body's surface and d_o to the surfaces of the obstacles,
//   g = step(d_b / delta(x)),   delta(x) = min(delta_max, ratio * d_o(x)),
// so that the layer is delta_max thick where the body is clear of everything and thins out towards an obstacle,
// reaching zero on it. The engines interpolate g in their H1 space of the field's order, setting it to 1 on the
// body's DOFs and 0 on the obstacles' DOFs exactly.

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace axmp {

// The layer: delta_max = kLayerFraction * (diagonal of the body's 3D bounding box; for a body of revolution, of the box
// from -r_max to r_max in x and y), thinned to kLayerObstacleRatio of the distance to the nearest obstacle. Any choice gives the same force for the exact field; these keep the layer a fixed
// geometric size under mesh refinement (so the force converges at the rate of the smooth functional), thick enough to
// span several elements of a usual surface mesh, and clear of the obstacles' own singular fields.
constexpr double kLayerFraction = 0.1;
constexpr double kLayerObstacleRatio = 0.5;

// C^2 step: 1 at s <= 0, 0 at s >= 1, 1 - s^3 (10 - 15 s + 6 s^2) between (first and second derivatives vanish at
// both ends, so the interpolant of g keeps the field's order of accuracy).
inline double layer_step(double s) {
  if (s <= 0) return 1.0;
  if (s >= 1) return 0.0;
  return 1.0 - s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
}

// The cutoff at a point at distance d_body from the body and d_obstacle from the nearest obstacle.
inline double layer_cutoff(double d_body, double d_obstacle, double delta_max, double ratio) {
  const double delta = std::min(delta_max, ratio * d_obstacle);
  if (!(delta > 0)) return 0.0;
  return layer_step(d_body / delta);
}

// Distance from points to a set of segments (dim 2) or triangles (dim 3), exact for the flat primitives. They are
// bucketed in a uniform grid of cells about twice their mean size, so a query visits only the cells within its cutoff
// and stops looking in a cell farther away than the nearest primitive found.
class SurfaceDistance {
 public:
  explicit SurfaceDistance(int dim) : dim_(dim) {}

  // a segment (dim 2: a, b) or a triangle (dim 3: a, b, c)
  void add(const double* a, const double* b, const double* c = nullptr) {
    Prim p{};
    for (int k = 0; k < dim_; ++k) {
      p.v[0][k] = a[k];
      p.v[1][k] = b[k];
      p.v[2][k] = (dim_ == 3 && c) ? c[k] : b[k];
    }
    prims_.push_back(p);
  }
  size_t size() const { return prims_.size(); }
  double lo(int k) const { return lo_[k]; }
  double hi(int k) const { return hi_[k]; }
  // length of the diagonal of the primitives' bounding box
  double diameter() const {
    double s = 0;
    for (int k = 0; k < dim_; ++k) s += (hi_[k] - lo_[k]) * (hi_[k] - lo_[k]);
    return std::sqrt(s);
  }

  // Bucket the primitives; call after the last add() and before the first query.
  void build() {
    for (int k = 0; k < 3; ++k) {
      lo_[k] = k < dim_ ? std::numeric_limits<double>::max() : 0.0;
      hi_[k] = k < dim_ ? -std::numeric_limits<double>::max() : 0.0;
    }
    double mean = 0;
    for (const Prim& p : prims_) {
      double plo[3], phi[3];
      box(p, plo, phi);
      double ext = 0;
      for (int k = 0; k < dim_; ++k) {
        lo_[k] = std::min(lo_[k], plo[k]);
        hi_[k] = std::max(hi_[k], phi[k]);
        ext = std::max(ext, phi[k] - plo[k]);
      }
      mean += ext;
    }
    if (prims_.empty()) return;
    mean /= static_cast<double>(prims_.size());
    // cells about twice the mean primitive extent, but no more than ~1e6 of them
    double measure = 1;
    for (int k = 0; k < dim_; ++k) measure *= std::max(hi_[k] - lo_[k], 1e-300);
    cell_ = std::max({2 * mean, std::pow(measure / 1e6, 1.0 / dim_), 1e-12 * std::max(diameter(), 1e-300)});
    for (int k = 0; k < 3; ++k) n_[k] = k < dim_ ? static_cast<int>(std::floor((hi_[k] - lo_[k]) / cell_)) + 1 : 1;
    cells_.assign(static_cast<size_t>(n_[0]) * n_[1] * n_[2], {});
    for (size_t i = 0; i < prims_.size(); ++i) {
      double plo[3], phi[3];
      box(prims_[i], plo, phi);
      int a[3], b[3];
      for (int k = 0; k < 3; ++k) {
        a[k] = k < dim_ ? index(k, plo[k]) : 0;
        b[k] = k < dim_ ? index(k, phi[k]) : 0;
      }
      for (int x = a[0]; x <= b[0]; ++x)
        for (int y = a[1]; y <= b[1]; ++y)
          for (int z = a[2]; z <= b[2]; ++z) cells_[flat(x, y, z)].push_back(static_cast<int>(i));
    }
  }

  // min(distance from x to the set, cutoff)
  double operator()(const double* x, double cutoff) const {
    double best = cutoff;
    if (prims_.empty() || !(cutoff > 0)) return best;
    int a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
    for (int k = 0; k < dim_; ++k) {
      if (x[k] + cutoff < lo_[k] || x[k] - cutoff > hi_[k]) return best;
      a[k] = index(k, x[k] - cutoff);
      b[k] = index(k, x[k] + cutoff);
    }
    for (int i = a[0]; i <= b[0]; ++i)
      for (int j = a[1]; j <= b[1]; ++j)
        for (int l = a[2]; l <= b[2]; ++l) {
          const std::vector<int>& c = cells_[flat(i, j, l)];
          if (c.empty()) continue;
          // distance from x to the cell's box: nothing in it is closer
          const int ijk[3] = {i, j, l};
          double bd = 0;
          for (int k = 0; k < dim_; ++k) {
            const double c0 = lo_[k] + ijk[k] * cell_, c1 = c0 + cell_;
            const double t = x[k] < c0 ? c0 - x[k] : (x[k] > c1 ? x[k] - c1 : 0.0);
            bd += t * t;
          }
          if (bd >= best * best) continue;
          for (int p : c) best = std::min(best, distance(prims_[p], x));
        }
    return best;
  }

  // exact distance from x to one primitive
  double distance_to(size_t i, const double* x) const { return distance(prims_[i], x); }

 private:
  struct Prim {
    double v[3][3];
  };
  int dim_;
  std::vector<Prim> prims_;
  double lo_[3] = {0, 0, 0}, hi_[3] = {0, 0, 0}, cell_ = 1;
  int n_[3] = {1, 1, 1};
  std::vector<std::vector<int>> cells_;

  int index(int k, double v) const {
    const double i = std::floor((v - lo_[k]) / cell_);  // clamped before the conversion (a huge cutoff)
    return static_cast<int>(std::clamp(i, 0.0, static_cast<double>(n_[k] - 1)));
  }
  size_t flat(int i, int j, int l) const { return (static_cast<size_t>(i) * n_[1] + j) * n_[2] + l; }
  void box(const Prim& p, double* plo, double* phi) const {
    for (int k = 0; k < 3; ++k) {
      plo[k] = std::min({p.v[0][k], p.v[1][k], p.v[2][k]});
      phi[k] = std::max({p.v[0][k], p.v[1][k], p.v[2][k]});
    }
  }
  static double seg(const double* a, const double* b, const double* x, int dim) {
    double ab2 = 0, t = 0;
    for (int k = 0; k < dim; ++k) {
      ab2 += (b[k] - a[k]) * (b[k] - a[k]);
      t += (x[k] - a[k]) * (b[k] - a[k]);
    }
    t = ab2 > 0 ? std::clamp(t / ab2, 0.0, 1.0) : 0.0;
    double d2 = 0;
    for (int k = 0; k < dim; ++k) {
      const double q = a[k] + t * (b[k] - a[k]) - x[k];
      d2 += q * q;
    }
    return std::sqrt(d2);
  }
  double distance(const Prim& p, const double* x) const {
    if (dim_ == 2) return seg(p.v[0], p.v[1], x, 2);
    const double* a = p.v[0];
    const double* b = p.v[1];
    const double* c = p.v[2];
    const double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const double e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    const double nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    const double edges = std::min({seg(a, b, x, 3), seg(b, c, x, 3), seg(c, a, x, 3)});
    if (!(nn > 0)) return edges;  // degenerate triangle
    // the foot of the perpendicular lies inside when it is on the inner side of all three edges
    auto side = [&](const double* p0, const double* p1) {
      const double u[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
      const double w[3] = {x[0] - p0[0], x[1] - p0[1], x[2] - p0[2]};
      const double cr[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
      return cr[0] * n[0] + cr[1] * n[1] + cr[2] * n[2];
    };
    if (side(a, b) >= 0 && side(b, c) >= 0 && side(c, a) >= 0) {
      const double h = (x[0] - a[0]) * n[0] + (x[1] - a[1]) * n[1] + (x[2] - a[2]) * n[2];
      return std::fabs(h) / std::sqrt(nn);
    }
    return edges;
  }
};

}  // namespace axmp
